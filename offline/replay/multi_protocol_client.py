"""Multi-protocol synchronous LLM client supporting Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses."""

from __future__ import annotations

import copy
import json
import math
import time
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from control_plane.config_loader.loader import ExecutionAction, LlmType, LoadedConfig
from control_plane.policy_engine.cache_cost import resolve_model_pricing
from control_plane.privacy.redactor import redact_secrets
from offline.ingest.pipeline import _load_pricing_table

_DEFAULT_ANTHROPIC_MAX_TOKENS = 8192
_DEFAULT_THINKING_BUDGET_TOKENS = 1024
_PRIVATE_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning"})
_PRIVATE_METADATA_KEYS = frozenset(
    {
        "reasoning",
        "reasoning_content",
        "privateReasoning",
        "thinking",
        "signature",
        "reasoning_details",
        "thinking_signature",
    }
)


class LLMCallError(RuntimeError):
    """Raised when an execution/judge LLM provider call fails or returns invalid JSON."""


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by an LLM provider."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMCallResult(BaseModel):
    """Structured result and token/cost telemetry from one LLM provider call."""

    model_config = ConfigDict(frozen=True)

    text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    raw_content_blocks: list[dict[str, Any]] = Field(default_factory=list)


def _default_pricing_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "data" / "pricing_table.json"
    return candidate if candidate.is_file() else None


def _as_non_neg_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(float(value)) or value < 0:
        return 0
    return int(value)


def _redact_error_excerpt(raw: str, auth_token: str) -> str:
    excerpt = redact_secrets(raw[:300])[0]
    if auth_token:
        excerpt = excerpt.replace(auth_token, "[REDACTED]")
    return excerpt


def _build_endpoint_url(base_url: str, llm_type: LlmType) -> str:
    base = base_url.strip().rstrip("/")
    if llm_type == "anthropic_message":
        if base.endswith("/v1/messages"):
            return base
        if base.endswith("/v1"):
            return f"{base}/messages"
        return f"{base}/v1/messages"
    if llm_type == "openai_completion":
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"
    if base.endswith("/responses"):
        return base
    if base.endswith("/v1"):
        return f"{base}/responses"
    return f"{base}/v1/responses"


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        trimmed = raw_args.strip()
        if not trimmed:
            return {}
        try:
            parsed = json.loads(trimmed)
        except Exception:
            return {"raw": raw_args}
        if isinstance(parsed, Mapping):
            return dict(parsed)
        return {"value": parsed}
    return {}


def _deep_strip_private_metadata(value: Any) -> Any:
    if isinstance(value, list):
        return [_deep_strip_private_metadata(item) for item in value]
    if not isinstance(value, Mapping):
        return value
    return {
        k: _deep_strip_private_metadata(v)
        for k, v in value.items()
        if k not in _PRIVATE_METADATA_KEYS
    }


def _sanitize_content_block(block: Any) -> Any | None:
    if not isinstance(block, Mapping):
        return _deep_strip_private_metadata(block)
    btype = block.get("type")
    if isinstance(btype, str) and btype in _PRIVATE_BLOCK_TYPES:
        return None
    out: dict[str, Any] = {}
    for k, v in block.items():
        if k in _PRIVATE_METADATA_KEYS:
            continue
        if (btype == "tool_use" and k == "input") or (btype == "tool_result" and k == "content"):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = _deep_strip_private_metadata(v)
    return out


def _sanitize_single_message(msg: Mapping[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    had_non_empty_blocks = False
    remaining_blocks = 0

    for k, v in msg.items():
        if k in _PRIVATE_METADATA_KEYS:
            continue
        if k == "content" and isinstance(v, list):
            had_non_empty_blocks = len(v) > 0
            cleaned_blocks: list[Any] = []
            for block in v:
                cleaned = _sanitize_content_block(block)
                if cleaned is not None:
                    cleaned_blocks.append(cleaned)
            remaining_blocks = len(cleaned_blocks)
            out["content"] = cleaned_blocks
            continue
        if k == "tool_calls" and isinstance(v, list):
            out["tool_calls"] = copy.deepcopy(v)
            continue
        out[k] = _deep_strip_private_metadata(v)

    if had_non_empty_blocks and remaining_blocks == 0:
        has_tool_calls = isinstance(out.get("tool_calls"), list) and len(out["tool_calls"]) > 0
        has_text = isinstance(out.get("text"), str) and bool(out["text"].strip())
        if not has_tool_calls and not has_text:
            return None
        out.pop("content", None)

    return out


def sanitize_messages_for_transition(
    messages: Sequence[Mapping[str, Any]],
    from_action: ExecutionAction | None,
    to_action: ExecutionAction,
    *,
    strip_thinking_on_anthropic_disable: bool = False,
) -> list[dict[str, Any]]:
    """Preserve history identically within the same (model_family, llm_type), strip private reasoning across boundaries."""
    same_family_and_proto = (
        from_action is not None
        and from_action.model_family == to_action.model_family
        and from_action.llm_type == to_action.llm_type
    )
    anthropic_disable_strip = (
        strip_thinking_on_anthropic_disable
        and to_action.llm_type == "anthropic_message"
        and to_action.thinking == "none"
        and (from_action is None or from_action.thinking == "max")
    )
    if same_family_and_proto and not anthropic_disable_strip:
        return [dict(m) for m in messages]
    if from_action is None and to_action.llm_type == "anthropic_message" and not anthropic_disable_strip:
        return [dict(m) for m in messages]

    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        cleaned = _sanitize_single_message(msg)
        if cleaned is not None:
            sanitized.append(cleaned)
    return sanitized


def _extract_text_from_message(msg: Mapping[str, Any]) -> str:
    if isinstance(msg.get("text"), str) and msg["text"]:
        return str(msg["text"])
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(str(block["text"]))
        return "\n".join(parts)
    return ""


def _serialize_tool_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            str(b["text"])
            for b in content
            if isinstance(b, Mapping) and b.get("type") == "text" and isinstance(b.get("text"), str)
        ]
        if text_parts and len(text_parts) == len(content):
            return "\n".join(text_parts)
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False)
    except Exception:
        return str(content)


def _normalize_tool_spec(tool: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    if isinstance(tool.get("function"), Mapping):
        fn = tool["function"]
        name = str(fn.get("name") or tool.get("name") or "")
        desc = str(fn.get("description") or "")
        params = dict(fn.get("parameters") or {"type": "object", "properties": {}})
        return name, desc, params
    name = str(tool.get("name") or "")
    desc = str(tool.get("description") or "")
    raw_schema = tool.get("input_schema") or tool.get("parameters") or {"type": "object", "properties": {}}
    return name, desc, dict(raw_schema)


def _format_anthropic_tools(tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    formatted: list[dict[str, Any]] = []
    for tool in tools:
        name, desc, params = _normalize_tool_spec(tool)
        if not name:
            continue
        formatted.append({"name": name, "description": desc, "input_schema": params})
    if formatted:
        formatted[-1]["cache_control"] = {"type": "ephemeral"}
    return formatted or None


def _format_openai_completion_tools(
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    formatted: list[dict[str, Any]] = []
    for tool in tools:
        name, desc, params = _normalize_tool_spec(tool)
        if not name:
            continue
        formatted.append(
            {
                "type": "function",
                "function": {"name": name, "description": desc, "parameters": params},
            }
        )
    return formatted or None


def _format_openai_response_tools(
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    formatted: list[dict[str, Any]] = []
    for tool in tools:
        name, desc, params = _normalize_tool_spec(tool)
        if not name:
            continue
        formatted.append(
            {
                "type": "function",
                "name": name,
                "description": desc,
                "parameters": params,
            }
        )
    return formatted or None


def _convert_openai_tool_calls_to_anthropic(raw_tool_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tool_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        name = str(fn.get("name") or tc.get("name") or "")
        if not name:
            continue
        tc_id = str(tc.get("id") or f"call_{idx}")
        raw_input = tc.get("arguments") if "arguments" in tc else fn.get("arguments")
        if "input" in tc and tc["input"] is not None:
            parsed_input = tc["input"]
        else:
            parsed_input = _parse_tool_arguments(raw_input)
        out.append({"type": "tool_use", "id": tc_id, "name": name, "input": parsed_input})
    return out


def _push_anthropic_message(
    target: list[dict[str, Any]],
    role: str,
    blocks: list[dict[str, Any]],
) -> None:
    if not blocks:
        return
    is_tool_result_only = role == "user" and all(b.get("type") == "tool_result" for b in blocks)
    if (
        is_tool_result_only
        and target
        and target[-1].get("role") == "user"
        and isinstance(target[-1].get("content"), list)
        and all(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in target[-1]["content"])
    ):
        target[-1]["content"] = [*target[-1]["content"], *blocks]
        return
    target.append({"role": role, "content": blocks})


def _format_anthropic_messages(
    messages: Sequence[Mapping[str, Any]],
    explicit_system: str | None = None,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
    system_parts: list[str] = [explicit_system] if explicit_system else []
    formatted: list[dict[str, Any]] = []

    for msg in messages:
        raw_role = str(msg.get("role") or "user").strip().lower()
        if raw_role == "system":
            if explicit_system is None:
                text = _extract_text_from_message(msg)
                if text:
                    system_parts.append(text)
            continue

        if raw_role in ("tool", "tool_output"):
            content = msg.get("content")
            if isinstance(content, list) and any(
                isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content
            ):
                _push_anthropic_message(formatted, "user", [dict(b) for b in content if isinstance(b, Mapping)])
                continue
            tool_call_id = str(msg.get("tool_call_id") or msg.get("tool_use_id") or "tool_call")
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": _serialize_tool_content(content if content is not None else msg.get("text")),
            }
            if msg.get("is_error") is True:
                block["is_error"] = True
            _push_anthropic_message(formatted, "user", [block])
            continue

        mapped_role = "assistant" if raw_role == "assistant" else "user"
        blocks: list[dict[str, Any]] = []
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            for b in raw_content:
                if not isinstance(b, Mapping):
                    continue
                if b.get("type") == "text" and isinstance(b.get("text"), str) and not b["text"]:
                    continue
                blocks.append(copy.deepcopy(dict(b)))
        else:
            text = raw_content if isinstance(raw_content, str) else _extract_text_from_message(msg)
            if text:
                blocks.append({"type": "text", "text": text})

        if mapped_role == "assistant" and isinstance(msg.get("tool_calls"), list):
            existing_ids = {
                str(b.get("id"))
                for b in blocks
                if b.get("type") == "tool_use" and isinstance(b.get("id"), str)
            }
            for tu in _convert_openai_tool_calls_to_anthropic(msg["tool_calls"]):
                if str(tu["id"]) not in existing_ids:
                    blocks.append(tu)

        if not blocks and mapped_role == "user":
            blocks.append({"type": "text", "text": ""})
        _push_anthropic_message(formatted, mapped_role, blocks)

    # Mark static prefix boundary with ephemeral cache_control on the prior message's last non-thinking block.
    if len(formatted) >= 2:
        prefix_blocks = formatted[-2].get("content")
        if isinstance(prefix_blocks, list):
            for block in reversed(prefix_blocks):
                if isinstance(block, dict) and block.get("type") not in _PRIVATE_BLOCK_TYPES:
                    block["cache_control"] = {"type": "ephemeral"}
                    break

    system_blocks: list[dict[str, Any]] | None = None
    if system_parts:
        joined = "\n\n".join(p for p in system_parts if p)
        if joined:
            system_blocks = [{"type": "text", "text": joined, "cache_control": {"type": "ephemeral"}}]

    return system_blocks, formatted


def _format_openai_messages(
    messages: Sequence[Mapping[str, Any]],
    explicit_system: str | None = None,
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    if explicit_system:
        formatted.append({"role": "system", "content": explicit_system})

    for msg in messages:
        cleaned_msg = _sanitize_single_message(msg)
        if cleaned_msg is None:
            continue

        role = str(cleaned_msg.get("role") or "user").strip()
        lowered_role = role.lower()
        existing_tool_calls = (
            _normalize_openai_tool_calls_list(cleaned_msg["tool_calls"])
            if isinstance(cleaned_msg.get("tool_calls"), list)
            else []
        )

        raw_content = cleaned_msg.get("content")
        if isinstance(raw_content, list):
            text_parts: list[str] = []
            tool_uses: list[Mapping[str, Any]] = []
            tool_results: list[Mapping[str, Any]] = []

            for block in raw_content:
                if not isinstance(block, Mapping):
                    continue
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str) and block["text"]:
                    text_parts.append(block["text"])
                elif btype == "tool_use":
                    tool_uses.append(block)
                elif btype == "tool_result":
                    tool_results.append(block)

            if tool_results:
                if text_parts:
                    formatted.append({"role": role, "content": "\n".join(text_parts)})
                for tr in tool_results:
                    formatted.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tr.get("tool_use_id") or tr.get("id") or ""),
                            "content": _serialize_tool_content(tr.get("content")),
                        }
                    )
                continue

            combined_calls = list(existing_tool_calls)
            seen_ids = {str(tc.get("id")) for tc in combined_calls if tc.get("id")}
            for idx, tu in enumerate(tool_uses):
                tc_id = str(tu.get("id") or f"call_{idx}")
                if tc_id not in seen_ids:
                    combined_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": str(tu.get("name") or ""),
                                "arguments": json.dumps(tu.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
                    seen_ids.add(tc_id)

            if combined_calls:
                formatted.append(
                    {
                        "role": "assistant" if lowered_role == "user" else role,
                        "content": "\n".join(text_parts) if text_parts else None,
                        "tool_calls": combined_calls,
                    }
                )
                continue

            if lowered_role in ("tool", "tool_output"):
                entry: dict[str, Any] = {
                    "role": "tool",
                    "content": "\n".join(text_parts) if text_parts else str(cleaned_msg.get("text") or ""),
                }
                if cleaned_msg.get("tool_call_id") is not None:
                    entry["tool_call_id"] = str(cleaned_msg["tool_call_id"])
                formatted.append(entry)
                continue

            if text_parts:
                formatted.append({"role": role, "content": "\n".join(text_parts)})
            elif isinstance(cleaned_msg.get("text"), str) and cleaned_msg["text"]:
                formatted.append({"role": role, "content": cleaned_msg["text"]})
            continue

        raw_text = (
            raw_content
            if isinstance(raw_content, str)
            else _extract_text_from_message(cleaned_msg)
        )
        if lowered_role in ("tool", "tool_output"):
            entry = {"role": "tool", "content": raw_text}
            if cleaned_msg.get("tool_call_id") is not None:
                entry["tool_call_id"] = str(cleaned_msg["tool_call_id"])
            formatted.append(entry)
            continue

        if existing_tool_calls:
            formatted.append(
                {
                    "role": role,
                    "content": raw_text if raw_text else None,
                    "tool_calls": existing_tool_calls,
                }
            )
            continue

        formatted.append({"role": role, "content": raw_text})

    return formatted


def _normalize_openai_tool_calls_list(raw_calls: Sequence[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, Mapping):
            continue
        tc_id = str(tc.get("id") or f"call_{idx}")
        if isinstance(tc.get("function"), Mapping):
            fn = tc["function"]
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}, ensure_ascii=False)
        else:
            name = str(tc.get("name") or "")
            raw_args = tc.get("arguments")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}, ensure_ascii=False)
        if not name:
            continue
        normalized.append(
            {
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return normalized


def _format_openai_responses_input(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    chat_msgs = _format_openai_messages(messages, explicit_system=None)
    items: list[dict[str, Any]] = []
    for msg in chat_msgs:
        role = msg.get("role")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(msg.get("tool_call_id") or ""),
                    "output": str(msg.get("content") or ""),
                }
            )
            continue
        if role == "assistant" and isinstance(msg.get("tool_calls"), list):
            if msg.get("content"):
                items.append({"role": "assistant", "content": str(msg["content"])})
            for tc in msg["tool_calls"]:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "arguments": str(fn.get("arguments") or "{}"),
                    }
                )
            continue
        items.append({"role": str(role or "user"), "content": str(msg.get("content") or "")})
    return items


class MultiProtocolLLMClient:
    """Synchronous HTTP client supporting anthropic_message, openai_completion, and openai_response."""

    def __init__(
        self,
        config: LoadedConfig,
        *,
        pricing_path: Path | None = None,
        timeout_sec: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        thinking_budget_tokens: int = _DEFAULT_THINKING_BUDGET_TOKENS,
        default_anthropic_max_tokens: int = _DEFAULT_ANTHROPIC_MAX_TOKENS,
    ) -> None:
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive, got {timeout_sec}")
        if thinking_budget_tokens <= 0:
            raise ValueError(f"thinking_budget_tokens must be positive, got {thinking_budget_tokens}")
        if default_anthropic_max_tokens <= 0:
            raise ValueError(
                f"default_anthropic_max_tokens must be positive, got {default_anthropic_max_tokens}"
            )

        self.config = config
        self.timeout_sec = float(timeout_sec)
        self.thinking_budget_tokens = int(thinking_budget_tokens)
        self.default_anthropic_max_tokens = int(default_anthropic_max_tokens)

        resolved_pricing = pricing_path if pricing_path is not None else _default_pricing_path()
        if pricing_path is not None and not Path(pricing_path).is_file():
            raise FileNotFoundError(f"Pricing table file not found: {pricing_path}")
        self.pricing: dict[str, dict[str, float]] = (
            _load_pricing_table(Path(resolved_pricing)) if resolved_pricing is not None else {}
        )

        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self.timeout_sec),
            "follow_redirects": False,
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = httpx.Client(**client_kwargs)
        self._finalizer = weakref.finalize(self, self._client.close)

    def __enter__(self) -> MultiProtocolLLMClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx.Client cleanly (idempotent)."""
        if self._finalizer.alive:
            self._finalizer()

    def build_request(
        self,
        action: ExecutionAction,
        messages: Sequence[Mapping[str, Any]],
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Construct ``(url, headers, body)`` adhering strictly to ``action.llm_type``."""
        url = _build_endpoint_url(action.base_url, action.llm_type)

        if action.llm_type == "anthropic_message":
            headers = {
                "content-type": "application/json",
                "x-api-key": action.auth_token,
                "anthropic-version": "2023-06-01",
            }
            system_blocks, formatted_msgs = _format_anthropic_messages(messages, system)
            requested_max = (
                max_tokens
                if max_tokens is not None
                else (action.max_output_tokens or self.default_anthropic_max_tokens)
            )
            resolved_max = (
                max(requested_max, self.thinking_budget_tokens + 1024)
                if action.thinking == "max"
                else requested_max
            )
            body: dict[str, Any] = {
                "model": action.model_id,
                "max_tokens": int(resolved_max),
                "messages": formatted_msgs,
            }
            if system_blocks is not None:
                body["system"] = system_blocks
            if action.thinking == "max":
                body["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget_tokens}
            elif action.thinking == "none":
                body["thinking"] = {"type": "disabled"}
            anthropic_tools = _format_anthropic_tools(tools)
            if anthropic_tools is not None:
                body["tools"] = anthropic_tools
            if temperature is not None and action.thinking != "max":
                body["temperature"] = float(temperature)
            return url, headers, body

        headers = {
            "content-type": "application/json",
            "authorization": f"Bearer {action.auth_token}",
        }
        resolved_max_opt = max_tokens if max_tokens is not None else action.max_output_tokens

        if action.llm_type == "openai_completion":
            body = {
                "model": action.model_id,
                "messages": _format_openai_messages(messages, system),
            }
            if resolved_max_opt is not None:
                body["max_tokens"] = int(resolved_max_opt)
            completion_tools = _format_openai_completion_tools(tools)
            if completion_tools is not None:
                body["tools"] = completion_tools
            if temperature is not None:
                body["temperature"] = float(temperature)
            if response_format is not None:
                body["response_format"] = dict(response_format)
            return url, headers, body

        # openai_response
        body = {
            "model": action.model_id,
            "input": _format_openai_responses_input(messages),
        }
        if system:
            body["instructions"] = system
        if resolved_max_opt is not None:
            body["max_output_tokens"] = int(resolved_max_opt)
        response_tools = _format_openai_response_tools(tools)
        if response_tools is not None:
            body["tools"] = response_tools
        if temperature is not None:
            body["temperature"] = float(temperature)
        return url, headers, body

    def _compute_cost(
        self,
        action: ExecutionAction,
        *,
        uncached_input: int,
        cached_input: int,
        cache_write: int,
        output: int,
    ) -> float:
        if action.model_id not in self.pricing:
            return 0.0
        in_price, cached_price, out_price, cache_write_price = resolve_model_pricing(
            action.model_id, self.pricing, llm_type=action.llm_type
        )
        return float(
            (
                max(0, uncached_input) * in_price
                + max(0, cached_input) * cached_price
                + max(0, cache_write) * cache_write_price
                + max(0, output) * out_price
            )
            / 1_000_000.0
        )

    def _parse_response(
        self,
        action: ExecutionAction,
        raw_json: Any,
        latency_ms: float,
    ) -> LLMCallResult:
        if not isinstance(raw_json, Mapping):
            raise LLMCallError(f"Expected JSON object from {action.model_id}")
        if raw_json.get("error") is not None or raw_json.get("type") == "error":
            err_raw = raw_json.get("error") if raw_json.get("error") is not None else raw_json
            err_str = (
                json.dumps(err_raw, ensure_ascii=False, default=str)
                if isinstance(err_raw, Mapping)
                else str(err_raw)
            )
            excerpt = _redact_error_excerpt(err_str, action.auth_token)
            raise LLMCallError(f"API error payload from {action.model_id}: {excerpt}")
        usage = raw_json.get("usage") if isinstance(raw_json.get("usage"), Mapping) else {}

        if action.llm_type == "anthropic_message":
            raw_blocks = raw_json.get("content")
            blocks = [dict(b) for b in raw_blocks if isinstance(b, Mapping)] if isinstance(raw_blocks, list) else []
            text_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            for idx, b in enumerate(blocks):
                btype = b.get("type")
                if btype == "text" and isinstance(b.get("text"), str):
                    text_parts.append(b["text"])
                elif btype == "tool_use":
                    name = str(b.get("name") or "")
                    if name:
                        args = _parse_tool_arguments(b.get("input"))
                        tool_calls.append(
                            ToolCall(
                                id=str(b.get("id") or f"tu_{idx}"),
                                name=name,
                                arguments=args,
                            )
                        )
            uncached_in = _as_non_neg_int(usage.get("input_tokens"))
            cached_in = _as_non_neg_int(usage.get("cache_read_input_tokens"))
            cache_write = _as_non_neg_int(usage.get("cache_creation_input_tokens"))
            output_tok = _as_non_neg_int(usage.get("output_tokens"))
            total_in = uncached_in + cached_in + cache_write
            cost = self._compute_cost(
                action,
                uncached_input=uncached_in,
                cached_input=cached_in,
                cache_write=cache_write,
                output=output_tok,
            )
            return LLMCallResult(
                text="\n".join(text_parts),
                tool_calls=tool_calls,
                input_tokens=total_in,
                cached_tokens=cached_in,
                cache_write_tokens=cache_write,
                output_tokens=output_tok,
                cost_usd=cost,
                latency_ms=latency_ms,
                raw_content_blocks=blocks,
            )

        if action.llm_type == "openai_completion":
            choices = raw_json.get("choices")
            if not isinstance(choices, list) or not choices:
                raise LLMCallError(
                    f"Missing or empty 'choices' in completion response from {action.model_id}"
                )
            first = choices[0]
            if not isinstance(first, Mapping):
                raise LLMCallError(
                    f"Malformed choice entry in completion response from {action.model_id}"
                )
            msg = first.get("message") if isinstance(first.get("message"), Mapping) else {}
            text = str(msg.get("content")) if isinstance(msg.get("content"), str) else ""
            raw_tcs = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
            tool_calls = []
            raw_blocks: list[dict[str, Any]] = []
            if text:
                raw_blocks.append({"type": "text", "text": text})
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                name = str(fn.get("name") or tc.get("name") or "")
                if not name:
                    continue
                tc_id = str(tc.get("id") or f"call_{idx}")
                args = _parse_tool_arguments(fn.get("arguments"))
                tool_calls.append(ToolCall(id=tc_id, name=name, arguments=args))
                raw_blocks.append({"type": "tool_use", "id": tc_id, "name": name, "input": args})

            details = (
                usage.get("prompt_tokens_details")
                if isinstance(usage.get("prompt_tokens_details"), Mapping)
                else {}
            )
            if usage.get("prompt_cache_hit_tokens") is not None:
                cached_in = _as_non_neg_int(usage.get("prompt_cache_hit_tokens"))
            else:
                cached_in = _as_non_neg_int(details.get("cached_tokens"))
            prompt_tok = _as_non_neg_int(usage.get("prompt_tokens"))
            if prompt_tok == 0 and (cached_in > 0 or usage.get("prompt_cache_miss_tokens") is not None):
                prompt_tok = cached_in + _as_non_neg_int(usage.get("prompt_cache_miss_tokens"))
            output_tok = _as_non_neg_int(usage.get("completion_tokens"))
            uncached_in = max(0, prompt_tok - cached_in)
            cost = self._compute_cost(
                action,
                uncached_input=uncached_in,
                cached_input=cached_in,
                cache_write=0,
                output=output_tok,
            )
            return LLMCallResult(
                text=text,
                tool_calls=tool_calls,
                input_tokens=prompt_tok,
                cached_tokens=cached_in,
                cache_write_tokens=0,
                output_tokens=output_tok,
                cost_usd=cost,
                latency_ms=latency_ms,
                raw_content_blocks=raw_blocks,
            )

        # openai_response
        output_text = raw_json.get("output_text")
        text = output_text if isinstance(output_text, str) else ""
        output_items = raw_json.get("output") if isinstance(raw_json.get("output"), list) else []
        text_chunks: list[str] = []
        tool_calls = []
        raw_blocks = []
        for idx, item in enumerate(output_items):
            if not isinstance(item, Mapping):
                continue
            raw_blocks.append(dict(item))
            itype = item.get("type")
            if itype == "function_call":
                name = str(item.get("name") or "")
                if name:
                    tool_calls.append(
                        ToolCall(
                            id=str(item.get("call_id") or item.get("id") or f"fc_{idx}"),
                            name=name,
                            arguments=_parse_tool_arguments(item.get("arguments")),
                        )
                    )
                continue
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                        text_chunks.append(part["text"])
        if not text and text_chunks:
            text = "\n".join(text_chunks)

        total_in = _as_non_neg_int(usage.get("input_tokens"))
        in_details = (
            usage.get("input_tokens_details")
            if isinstance(usage.get("input_tokens_details"), Mapping)
            else {}
        )
        cached_in = _as_non_neg_int(in_details.get("cached_tokens"))
        output_tok = _as_non_neg_int(usage.get("output_tokens"))
        uncached_in = max(0, total_in - cached_in)
        cost = self._compute_cost(
            action,
            uncached_input=uncached_in,
            cached_input=cached_in,
            cache_write=0,
            output=output_tok,
        )
        return LLMCallResult(
            text=text,
            tool_calls=tool_calls,
            input_tokens=total_in,
            cached_tokens=cached_in,
            cache_write_tokens=0,
            output_tokens=output_tok,
            cost_usd=cost,
            latency_ms=latency_ms,
            raw_content_blocks=raw_blocks,
        )

    def complete(
        self,
        action: ExecutionAction,
        messages: Sequence[Mapping[str, Any]],
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Mapping[str, Any] | None = None,
        timeout_sec: float | None = None,
    ) -> LLMCallResult:
        """Execute one synchronous provider request and parse tokens, cache stats, tool calls, and USD cost."""
        if timeout_sec is not None:
            if not math.isfinite(float(timeout_sec)) or float(timeout_sec) <= 0.0:
                raise TimeoutError(f"LLM request to {action.model_id} timed out")
            effective_timeout = min(self.timeout_sec, float(timeout_sec))
        else:
            effective_timeout = self.timeout_sec

        url, headers, body = self.build_request(
            action,
            messages,
            system=system,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
        )
        t0 = time.perf_counter()
        try:
            resp = self._client.post(
                url,
                headers=headers,
                json=body,
                timeout=httpx.Timeout(effective_timeout),
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"LLM request to {action.model_id} timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMCallError(f"LLM request to {action.model_id} failed ({type(exc).__name__})") from exc
        latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

        if not (200 <= resp.status_code < 300):
            excerpt = _redact_error_excerpt(resp.text, action.auth_token)
            raise LLMCallError(
                f"HTTP {resp.status_code} from {action.model_id}: {excerpt}"
            )

        try:
            payload = resp.json()
        except Exception as exc:
            raise LLMCallError(f"Invalid JSON response from {action.model_id}") from exc

        return self._parse_response(action, payload, latency_ms)
