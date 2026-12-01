"""Single-call Jev/Clef decision client aligned with dsh-system1 and Workers AI."""

from __future__ import annotations

import json
import math
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, field_validator

from control_plane.config_loader.loader import DecisionModelConfig
from control_plane.privacy.redactor import redact_secrets

_CLEF_SHORT_IDS = frozenset({"clef", "clef-flash", "clef-omni"})
_PROB_SUM_MIN = 0.95
_PROB_SUM_MAX = 1.05
_MAX_ONLINE_QUESTIONS = 9
_MAX_BATCH_QUESTIONS = 60


class MalformedDecisionError(RuntimeError):
    """Raised when Jev/Clef fails, times out, or returns an invalid decision payload."""


class QuestionSpec(BaseModel):
    """Validated discrete-choice question specification requiring an 'unclear' option."""

    model_config = ConfigDict(extra="forbid")

    id: str
    prompt: str
    options: list[str]

    @field_validator("id", "prompt")
    @classmethod
    def _validate_non_empty_text(cls, value: str, info: Any) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must be a non-empty string")
        return cleaned

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: list[str]) -> list[str]:
        if any(not isinstance(opt, str) or not opt.strip() for opt in value):
            raise ValueError("All options must be non-empty strings")
        if len(set(value)) != len(value):
            raise ValueError("options must not contain duplicates")
        if len(set(value)) < 2:
            raise ValueError("options must contain at least 2 unique choices")
        if "unclear" not in value:
            raise ValueError("options must include 'unclear'")
        return list(value)


class DecisionResult(BaseModel):
    """Normalized probability output and metering metadata from a single classifier call."""

    model_config = ConfigDict(frozen=True)

    probabilities: dict[str, dict[str, float]]
    latency_ms: float
    classifier_cost_usd: float
    raw_question_count: int


def _resolve_endpoint(
    config: DecisionModelConfig, clef_model_slug: str | None
) -> tuple[str, str, str]:
    """Return ``(url, request_model, wire_mode)`` without double slashes or hardcoded IDs."""
    raw_base = config.base_url.strip()
    parsed = urlparse(raw_base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("DecisionModelConfig.base_url must be an absolute HTTP(S) URL")

    base = raw_base.rstrip("/")
    model_id = config.model_id.strip()
    if not model_id:
        raise ValueError("DecisionModelConfig.model_id must be non-empty")

    model_lower = model_id.lower()
    is_clef = (
        clef_model_slug is not None
        or model_lower in _CLEF_SHORT_IDS
        or model_lower.startswith("@cf/")
        or "/ai/run" in parsed.path
    )
    if is_clef:
        if clef_model_slug is not None:
            slug = clef_model_slug.strip().strip("/")
            if not slug:
                raise ValueError("clef_model_slug must be non-empty when provided")
            if "/" not in slug and slug in _CLEF_SHORT_IDS:
                slug = f"@cf/cloudflare/{slug}"
        else:
            raw_slug = model_id.strip("/")
            slug = raw_slug if raw_slug.startswith("@cf/") else f"@cf/cloudflare/{raw_slug}"

        if base.endswith(f"/{slug}") or "/@cf/" in base:
            url = base
        else:
            url = f"{base}/{slug}"
        request_model = slug.rsplit("/", 1)[-1]
        return url, request_model, "clef"

    if config.llm_type == "openai_response":
        url = base if base.endswith("/responses") else f"{base}/responses"
        return url, model_id, "openai_response"

    url = (
        base
        if (base.endswith("/v1/systemone") or base.endswith("/systemone"))
        else f"{base}/v1/systemone"
    )
    return url, model_id, "systemone"


def _build_request_body(
    wire_mode: str,
    request_model: str,
    state_text: str,
    questions: list[QuestionSpec],
) -> dict[str, Any]:
    """Serialize request payload matching Cloudflare Clef, SystemOne, or OpenAI Responses."""
    if wire_mode == "openai_response":
        return {
            "model": request_model,
            "instructions": (
                "Classify the provided state against every question. "
                "Return strict JSON with top-level key 'answers' mapping each question id "
                "to an object of option probabilities summing to 1.0."
            ),
            "input": json.dumps(
                {
                    "state": state_text,
                    "questions": {
                        q.id: {"prompt": q.prompt, "options": q.options}
                        for q in questions
                    },
                },
                ensure_ascii=False,
            ),
            "text": {"format": {"type": "json_object"}},
        }

    return {
        "model": request_model,
        "state": state_text,
        "questions": {
            q.id: {
                "type": "choice",
                "instructions": q.prompt,
                "criteria": {opt: opt for opt in q.options},
            }
            for q in questions
        },
    }


def _parse_json_text_block(raw_text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_text)
    except Exception as exc:
        raise MalformedDecisionError("Invalid JSON inside text response envelope") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answers"), dict):
        raise MalformedDecisionError("Text response JSON missing 'answers' object")
    return parsed["answers"]


def _extract_answers_mapping(raw_json: Any) -> dict[str, Any]:
    """Extract question->answer mapping from Cloudflare, SystemOne, OpenAI Responses, or direct mocks."""
    if not isinstance(raw_json, dict):
        raise MalformedDecisionError("Decision response must be a JSON object")

    payload: dict[str, Any] = raw_json
    if "success" in raw_json:
        if raw_json.get("success") is not True:
            raise MalformedDecisionError("Cloudflare Clef request did not return success=true")
        result = raw_json.get("result")
        if not isinstance(result, dict):
            raise MalformedDecisionError("Cloudflare Clef envelope missing 'result' object")
        payload = result

    if "answers" in payload:
        answers = payload["answers"]
        if not isinstance(answers, dict):
            raise MalformedDecisionError("Response field 'answers' must be an object")
        return answers

    if isinstance(payload.get("output_text"), str):
        return _parse_json_text_block(payload["output_text"])

    output_items = payload.get("output")
    if isinstance(output_items, list):
        chunks: list[str] = []
        for item in output_items:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") in (None, "output_text", "text")
                    and isinstance(part.get("text"), str)
                ):
                    chunks.append(part["text"])
        if chunks:
            return _parse_json_text_block("".join(chunks))

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict) and isinstance(first.get("message"), dict):
            content = first["message"].get("content")
            if isinstance(content, str):
                return _parse_json_text_block(content)

    raise MalformedDecisionError("Decision response missing 'answers' mapping")


def _extract_prob_map(qid: str, entry: Any) -> dict[str, Any]:
    """Extract option->probability dict from either SystemOne/Clef choice object or direct mapping."""
    if not isinstance(entry, dict):
        raise MalformedDecisionError(f"Answer for question {qid!r} must be an object")

    if "status" in entry and entry["status"] != "ok":
        raise MalformedDecisionError(f"Question {qid!r} returned non-ok status")

    if "probabilities" in entry:
        probs = entry["probabilities"]
        if not isinstance(probs, dict):
            raise MalformedDecisionError(f"Question {qid!r} 'probabilities' must be an object")
        if "type" in entry and entry["type"] != "choice":
            raise MalformedDecisionError(
                f"Question {qid!r} returned unexpected answer type {entry['type']!r}"
            )
        return probs

    if "answer" in entry and isinstance(entry["answer"], dict):
        nested = entry["answer"]
        if "type" in nested and nested["type"] != "choice":
            raise MalformedDecisionError(
                f"Question {qid!r} returned unexpected nested type {nested['type']!r}"
            )
        probs = nested.get("probabilities")
        if isinstance(probs, dict):
            return probs

    return entry


def _validate_and_normalize_probs(
    question: QuestionSpec, raw_entry: Any
) -> dict[str, float]:
    """Validate completeness, option bounds, unclear key, sum tolerance, and normalize to 1.0."""
    prob_map = _extract_prob_map(question.id, raw_entry)
    expected_opts = set(question.options)
    if (
        isinstance(raw_entry, dict)
        and "probabilities" in raw_entry
        and "choice" in raw_entry
        and raw_entry["choice"] is not None
    ):
        choice_val = raw_entry["choice"]
        if not isinstance(choice_val, str) or choice_val not in expected_opts:
            raise MalformedDecisionError(
                f"Question {question.id!r} choice {choice_val!r} not in expected options"
            )
    actual_opts = set(prob_map.keys())

    if "unclear" not in prob_map:
        raise MalformedDecisionError(
            f"Question {question.id!r} missing required 'unclear' probability"
        )

    missing_opts = expected_opts - actual_opts
    if missing_opts:
        raise MalformedDecisionError(
            f"Question {question.id!r} missing options: {sorted(missing_opts)}"
        )

    extra_opts = actual_opts - expected_opts
    if extra_opts:
        raise MalformedDecisionError(
            f"Question {question.id!r} contains extra options: {sorted(extra_opts)}"
        )

    validated: dict[str, float] = {}
    for opt in question.options:
        raw_val = prob_map[opt]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise MalformedDecisionError(
                f"Question {question.id!r} option {opt!r} has invalid probability type"
            )
        val = float(raw_val)
        if math.isnan(val) or math.isinf(val):
            raise MalformedDecisionError(
                f"Question {question.id!r} option {opt!r} probability is NaN/Inf"
            )
        if val < 0.0 or val > 1.0:
            raise MalformedDecisionError(
                f"Question {question.id!r} option {opt!r} probability {val} outside [0, 1]"
            )
        validated[opt] = val

    total = sum(validated.values())
    if not math.isfinite(total) or total < _PROB_SUM_MIN or total > _PROB_SUM_MAX:
        raise MalformedDecisionError(
            f"Question {question.id!r} probability sum {total:.6f} outside [{_PROB_SUM_MIN}, {_PROB_SUM_MAX}]"
        )

    return {opt: val / total for opt, val in validated.items()}


class JevDecisionClient:
    """Strict single-call client for Jev/Clef discrete-choice classification endpoints."""

    def __init__(
        self,
        config: DecisionModelConfig,
        redact_enabled: bool = True,
        timeout_sec: float = 1.2,
        cost_per_call_usd: float = 0.0002,
        transport: httpx.AsyncBaseTransport | None = None,
        clef_model_slug: str | None = None,
    ) -> None:
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        if cost_per_call_usd < 0:
            raise ValueError("cost_per_call_usd must be non-negative")

        self.config = config
        self.redact_enabled = redact_enabled
        self.timeout_sec = timeout_sec
        self.cost_per_call_usd = cost_per_call_usd
        self._transport = transport
        self._clef_model_slug = clef_model_slug
        self._endpoint_url, self._request_model, self._wire_mode = _resolve_endpoint(
            config, clef_model_slug
        )
        self._client: httpx.AsyncClient | None = None

    def _new_async_client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self.timeout_sec),
            "follow_redirects": False,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    @property
    def is_open(self) -> bool:
        """Return True when the pooled AsyncClient is currently open."""
        return self._client is not None and not self._client.is_closed

    async def __aenter__(self) -> JevDecisionClient:
        if self._client is None:
            self._client = self._new_async_client()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the pooled AsyncClient if entered via async context manager."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _post_once(self, body: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        if self._client is not None:
            return await self._client.post(self._endpoint_url, json=body, headers=headers)
        async with self._new_async_client() as client:
            return await client.post(self._endpoint_url, json=body, headers=headers)

    async def classify_once(
        self,
        packet_text: str,
        questions: list[QuestionSpec],
        *,
        allow_candidate_batch: bool = False,
    ) -> DecisionResult:
        """Classify ``packet_text`` against all ``questions`` in strictly one HTTP call."""
        max_questions = _MAX_BATCH_QUESTIONS if allow_candidate_batch else _MAX_ONLINE_QUESTIONS
        if not 1 <= len(questions) <= max_questions:
            raise ValueError(
                f"questions count must be in [1, {max_questions}], got {len(questions)}"
            )

        seen_ids: set[str] = set()
        for q in questions:
            if q.id in seen_ids:
                raise ValueError(f"Duplicate question id: {q.id!r}")
            seen_ids.add(q.id)
            if "unclear" not in q.options:
                raise ValueError(f"Question {q.id!r} options must contain 'unclear'")

        outbound_text = redact_secrets(packet_text)[0] if self.redact_enabled else packet_text
        body = _build_request_body(
            self._wire_mode, self._request_model, outbound_text, questions
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.auth_token.strip():
            headers["Authorization"] = f"Bearer {self.config.auth_token.strip()}"

        t0 = time.perf_counter()
        try:
            response = await self._post_once(body, headers)
        except httpx.HTTPError as exc:
            raise MalformedDecisionError(
                f"Jev/Clef HTTP call failed ({type(exc).__name__})"
            ) from exc
        latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

        if not (200 <= response.status_code < 300):
            raise MalformedDecisionError(
                f"Jev/Clef returned non-2xx status HTTP {response.status_code}"
            )

        try:
            raw_json = response.json()
        except Exception as exc:
            raise MalformedDecisionError("Invalid JSON in Jev/Clef response") from exc

        raw_answers = _extract_answers_mapping(raw_json)
        expected_ids = [q.id for q in questions]
        missing_qids = [qid for qid in expected_ids if qid not in raw_answers]
        if missing_qids:
            raise MalformedDecisionError(
                f"Response missing questions: {', '.join(missing_qids)}"
            )

        extra_qids = set(raw_answers.keys()) - seen_ids
        if extra_qids:
            raise MalformedDecisionError(
                f"Response contains unexpected questions: {sorted(extra_qids)}"
            )

        normalized_probs = {
            q.id: _validate_and_normalize_probs(q, raw_answers[q.id])
            for q in questions
        }

        return DecisionResult(
            probabilities=normalized_probs,
            latency_ms=latency_ms,
            classifier_cost_usd=self.cost_per_call_usd,
            raw_question_count=len(raw_answers),
        )
