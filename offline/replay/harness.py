"""3-repeat verifiable multi-turn coding/terminal task replay harness across 5 baseline arms."""

from __future__ import annotations

import inspect
import json
import os
import signal
import statistics
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from control_plane.api.schemas import RouteRequest, RouteResponse, VisibleMessage
from control_plane.config_loader.loader import ExecutionAction, LoadedConfig
from control_plane.policy_engine.engine import encode_action_key
from offline.policy.baselines import (
    _read_shift_router_reference,
    decide_shift_router_tier,
    parse_shift_router_judge_reply,
)
from offline.replay.multi_protocol_client import (
    LLMCallError,
    LLMCallResult,
    MultiProtocolLLMClient,
    sanitize_messages_for_transition,
)

ALL_REPLAY_ARMS: tuple[str, ...] = (
    "all_flash",
    "all_strong",
    "fail_escalate",
    "shift_router_orig",
    "adaptive_router",
)

_REPLAY_SYSTEM_PROMPT = (
    "You are an autonomous software engineer working inside an isolated project directory. "
    "Use the provided tools (read_file, write_file, run_shell) to inspect files, apply edits, "
    "and verify your work locally. Keep changes minimal, accurate, and compliant with all user turns. "
    "Once all requested changes for the current turn are complete, reply concisely with a summary."
)

_REPLAY_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "read_file",
        "description": "Read a UTF-8 file relative to the workspace directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside the workspace."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write UTF-8 text to a file relative to the workspace directory (creates parent dirs).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside the workspace."},
                "content": {"type": "string", "description": "Full UTF-8 file content to write."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_shell",
        "description": "Run a shell command inside the workspace directory and return exit code, stdout, and stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."}
            },
            "required": ["command"],
        },
    },
)

_MAX_TOOL_OUTPUT_CHARS = 16000


def _validate_relative_sandbox_path(raw_path: str) -> str:
    if not isinstance(raw_path, str):
        raise ValueError("Sandbox file path must be a string")
    cleaned = raw_path.strip()
    if not cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid sandbox file path: {raw_path!r}")
    if cleaned.startswith("/") or cleaned.startswith("\\") or ":" in cleaned.split("/", 1)[0]:
        raise ValueError(f"Absolute or drive-prefixed path forbidden in sandbox: {raw_path!r}")
    norm = cleaned.replace("\\", "/")
    posix = PurePosixPath(norm)
    if posix.is_absolute() or ".." in posix.parts or norm in (".", "./"):
        raise ValueError(f"Path traversal forbidden in sandbox: {raw_path!r}")
    return norm


class ReplayTask(BaseModel):
    """Single verifiable multi-turn coding/terminal task definition."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    setup_files: dict[str, str] = Field(default_factory=dict)
    user_turns: list[str] = Field(min_length=1)
    verify_cmd: str
    max_tool_steps_per_turn: int = Field(default=6, ge=1)
    timeout_sec: int = Field(default=120, ge=1)

    @field_validator("task_id", "verify_cmd")
    @classmethod
    def _validate_non_empty(cls, value: str, info: Any) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must be non-empty")
        return cleaned

    @field_validator("user_turns")
    @classmethod
    def _validate_turns(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("user_turns must contain at least one turn")
        cleaned = [str(turn).strip() for turn in value]
        if any(not t for t in cleaned):
            raise ValueError("Every user turn must be a non-empty string")
        return cleaned

    @field_validator("setup_files")
    @classmethod
    def _validate_setup_files(cls, value: dict[str, str]) -> dict[str, str]:
        validated: dict[str, str] = {}
        for rel_path, content in value.items():
            norm = _validate_relative_sandbox_path(rel_path)
            validated[norm] = str(content)
        return validated


class AttemptRecord(BaseModel):
    """Execution telemetry and verification record for one (arm, task, repeat)."""

    model_config = ConfigDict(frozen=True)

    arm: str
    task_id: str
    repeat_index: int
    session_id: str
    passed: bool
    failure_type: str
    cost_is_lower_bound: bool = False
    execution_cost_usd: float
    classifier_cost_usd: float
    total_cost_usd: float
    e2e_latency_ms: float
    input_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    output_tokens: int
    cache_hit_ratio: float
    route_calls: int
    llm_calls: int
    models_used: list[str]
    decision_reasons: list[str] = Field(default_factory=list)
    escalated: bool = False
    cache_break_count: int = 0
    verify_returncode: int | None = None
    error_message: str | None = None


class ArmMetrics(BaseModel):
    """Aggregated evaluation metrics for one baseline or adaptive arm."""

    model_config = ConfigDict(frozen=True)

    arm: str
    attempts: int
    passed_attempts: int
    pass_rate: float
    total_tasks: int
    all_repeats_passed_tasks: int
    all_repeats_pass_rate: float
    execution_cost_usd: float
    classifier_cost_usd: float
    total_cost_usd: float
    cost_per_successful_task: float | None
    median_e2e_latency_ms: float
    cache_hit_ratio: float
    timeout_count: int
    cost_lower_bound_count: int


class ReplayReport(BaseModel):
    """Complete multi-arm 3-repeat replay report."""

    model_config = ConfigDict(frozen=True)

    repeats: int
    total_tasks: int
    arms: dict[str, ArmMetrics]
    attempts_log: list[AttemptRecord]
    shift_router_ref_commit: str | None = None
    shift_router_judge_prompt_sha256: str | None = None
    out_report_path: str | None = None


def load_replay_tasks(tasks_path: Path) -> list[ReplayTask]:
    """Load and validate ReplayTask entries from a JSONL file."""
    path = Path(tasks_path)
    if not path.is_file():
        raise FileNotFoundError(f"Replay tasks JSONL not found: {path}")
    tasks: list[ReplayTask] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
        task = ReplayTask.model_validate(payload)
        if task.task_id in seen_ids:
            raise ValueError(f"Duplicate task_id {task.task_id!r} at {path}:{line_no}")
        seen_ids.add(task.task_id)
        tasks.append(task)
    if not tasks:
        raise ValueError(f"No replay tasks found in {path}")
    return tasks


def _resolve_sandbox_target(sandbox_dir: Path, raw_path: str) -> Path:
    norm = _validate_relative_sandbox_path(raw_path)
    root = sandbox_dir.resolve()
    target = (root / norm).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path escapes sandbox root: {raw_path!r}")
    return target


def _populate_sandbox(sandbox_dir: Path, setup_files: Mapping[str, str]) -> None:
    for rel_path, content in setup_files.items():
        dest = _resolve_sandbox_target(sandbox_dir, rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def _run_subprocess_with_pg_kill(
    cmd: str,
    *,
    cwd: Path,
    timeout_sec: float,
) -> tuple[bool, int | None, str, str]:
    """Execute a shell command in its own process group, killing all descendants on timeout."""
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return False, proc.returncode, stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            proc.kill()
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            stdout, stderr = "", ""
        return True, None, stdout or "", stderr or ""
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()


def _execute_sandbox_tool(
    sandbox_dir: Path,
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    shell_timeout_sec: float,
) -> tuple[str, bool, bool]:
    """Run one sandboxed tool call; returns ``(output_text, is_error, timed_out)``."""
    try:
        if tool_name == "read_file":
            raw_path = str(arguments.get("path") or "")
            target = _resolve_sandbox_target(sandbox_dir, raw_path)
            if not target.is_file():
                return f"Error: file not found: {raw_path}", True, False
            text = target.read_text(encoding="utf-8")
            if len(text) > _MAX_TOOL_OUTPUT_CHARS:
                text = text[:_MAX_TOOL_OUTPUT_CHARS] + "\n...[truncated]"
            return text, False, False

        if tool_name == "write_file":
            raw_path = str(arguments.get("path") or "")
            content = str(arguments.get("content") or "")
            target = _resolve_sandbox_target(sandbox_dir, raw_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"OK: wrote {raw_path} ({len(content)} chars)", False, False

        if tool_name == "run_shell":
            command = str(arguments.get("command") or "").strip()
            if not command:
                return "Error: command must be non-empty", True, False
            timed_out, rc, stdout, stderr = _run_subprocess_with_pg_kill(
                command, cwd=sandbox_dir, timeout_sec=max(0.05, shell_timeout_sec)
            )
            if timed_out:
                return f"Error: command timed out after {shell_timeout_sec:.1f}s", True, True
            combined = f"exit_code={rc}\nstdout:\n{stdout}\nstderr:\n{stderr}"
            if len(combined) > _MAX_TOOL_OUTPUT_CHARS:
                combined = combined[:_MAX_TOOL_OUTPUT_CHARS] + "\n...[truncated]"
            return combined, rc != 0, False

        return f"Error: unknown tool {tool_name!r}", True, False
    except Exception as exc:
        return f"Error: {exc}", True, False


def _accepts_kwarg(target: Any, name: str) -> bool:
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _invoke_llm_complete(
    llm_client: Any,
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
    kwargs: dict[str, Any] = {}
    if system is not None:
        kwargs["system"] = system
    if tools is not None:
        kwargs["tools"] = tools
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature
    if response_format is not None:
        kwargs["response_format"] = response_format

    if hasattr(llm_client, "complete"):
        target_fn = llm_client.complete
    elif callable(llm_client):
        target_fn = llm_client
    else:
        raise TypeError("llm_client must provide .complete(...) or be callable")

    if timeout_sec is not None and _accepts_kwarg(target_fn, "timeout_sec"):
        kwargs["timeout_sec"] = float(timeout_sec)

    raw = target_fn(action, messages, **kwargs)

    if isinstance(raw, LLMCallResult):
        return raw
    return LLMCallResult.model_validate(raw)


def _sidecar_fallback_response(
    req: RouteRequest,
    strong_anchor: ExecutionAction,
) -> RouteResponse:
    return RouteResponse(
        trace_id=f"fb-{req.session_id}-{req.turn_id or '0'}",
        session_id=req.session_id,
        route_source="sidecar_fallback",
        selected_model=strong_anchor.model_id,
        thinking=strong_anchor.thinking,
        fallback_chain=[],
        policy_version="fallback",
        bucket="stable",
        rollout_id="fallback",
        decision_reason="sidecar_fallback_error",
        clef_called=False,
        clef_probs={},
        classifier_cost_usd=0.0,
        clef_latency_ms=0.0,
        local_latency_ms=0.0,
        cache_suppressed_downgrade=False,
        cache_break=False,
        expected_cost_usd=0.0,
        selected_expected_loss=0.0,
        fallback_triggered=True,
    )


def _call_sidecar_route(
    route_client: Any,
    sidecar_url: str,
    req: RouteRequest,
    *,
    strong_anchor: ExecutionAction,
    timeout_sec: float | None = None,
) -> RouteResponse:
    has_route = hasattr(route_client, "route")
    has_post = hasattr(route_client, "post")
    if not has_route and not has_post and not callable(route_client):
        raise TypeError("route_client must be an httpx.Client, provide .route/.post, or be callable")

    try:
        if has_route:
            if timeout_sec is not None and _accepts_kwarg(route_client.route, "timeout_sec"):
                raw = route_client.route(req, timeout_sec=float(timeout_sec))
            else:
                raw = route_client.route(req)
            return raw if isinstance(raw, RouteResponse) else RouteResponse.model_validate(raw)
        if has_post:
            payload = req.model_dump(mode="json")
            has_base = getattr(route_client, "base_url", None)
            target = "/v1/route" if has_base else f"{sidecar_url.rstrip('/')}/v1/route"
            post_kwargs: dict[str, Any] = {"json": payload}
            if timeout_sec is not None and (
                isinstance(route_client, httpx.Client) or _accepts_kwarg(route_client.post, "timeout")
            ):
                post_kwargs["timeout"] = min(10.0, max(0.05, float(timeout_sec)))
            resp = route_client.post(target, **post_kwargs)
            if hasattr(resp, "raise_for_status"):
                resp.raise_for_status()
            data = resp.json() if hasattr(resp, "json") else resp
            return RouteResponse.model_validate(data)
        try:
            raw = route_client(req)
        except TypeError:
            raw = route_client(req.model_dump(mode="json"))
        return raw if isinstance(raw, RouteResponse) else RouteResponse.model_validate(raw)
    except Exception:
        return _sidecar_fallback_response(req, strong_anchor)


def _resolve_execution_action(
    config: LoadedConfig,
    model_id: str,
    thinking: str | None,
) -> ExecutionAction:
    for action in config.execution_actions:
        if action.model_id == model_id and action.thinking == thinking:
            return action
    for action in config.execution_actions:
        if action.model_id == model_id:
            return action
    return config.strong_anchor


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(len(text.split()), (len(text) + 3) // 4)


def _build_assistant_history_message(
    action: ExecutionAction,
    res: LLMCallResult,
) -> dict[str, Any]:
    if action.llm_type == "anthropic_message" and res.raw_content_blocks:
        return {"role": "assistant", "content": list(res.raw_content_blocks)}
    if res.tool_calls:
        return {
            "role": "assistant",
            "content": res.text,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in res.tool_calls
            ],
        }
    return {"role": "assistant", "content": res.text}


def _default_shift_router_ref_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "references" / "dsh-shift-router"


def _run_single_execution_attempt(
    *,
    arm: str,
    task: ReplayTask,
    repeat_index: int,
    session_id: str,
    config: LoadedConfig,
    llm_client: Any,
    route_client: Any,
    sidecar_url: str,
    fixed_action: ExecutionAction | None = None,
    shift_router_ctx: Mapping[str, Any] | None = None,
) -> AttemptRecord:
    attempt_start = time.monotonic()
    deadline = attempt_start + float(task.timeout_sec)

    exec_cost = 0.0
    clf_cost = 0.0
    clf_latency_ms = 0.0
    llm_latency_ms = 0.0
    total_input_tok = 0
    total_cached_tok = 0
    total_cache_write_tok = 0
    total_output_tok = 0
    route_calls = 0
    llm_calls = 0
    models_used: list[str] = []
    decision_reasons: list[str] = []
    cache_break_count = 0

    history: list[dict[str, Any]] = []
    visible_messages: list[VisibleMessage] = []
    prev_action: ExecutionAction | None = None
    prev_prefix_tokens = 0
    last_turn_end: float | None = None

    # shift_router_orig session state
    sr_tier = "fast"
    sr_fast_streak = 0
    sr_downgrade_memory = 2
    sr_idle_boundary_sec = 300.0
    sr_share_family = config.flash_anchor.model_family == config.strong_anchor.model_family

    timed_out = False
    llm_failed_msg: str | None = None
    verify_err_msg: str | None = None

    with tempfile.TemporaryDirectory(prefix=f"replay_{arm}_{task.task_id}_") as tmp_dir:
        sandbox_dir = Path(tmp_dir)
        _populate_sandbox(sandbox_dir, task.setup_files)

        for turn_idx, user_turn in enumerate(task.user_turns):
            remaining_sec = deadline - time.monotonic()
            if remaining_sec <= 0.0:
                timed_out = True
                verify_err_msg = f"attempt timed out before turn {turn_idx} after {task.timeout_sec}s"
                break

            fallback_actions: list[ExecutionAction] = []

            if arm == "adaptive_router":
                route_req = RouteRequest(
                    session_id=session_id,
                    turn_id=f"turn-{turn_idx}",
                    request_text=user_turn,
                    last_two_visible_messages=list(visible_messages[-2:]),
                    cache_sticky_model=prev_action.model_id if prev_action else None,
                    cache_sticky_thinking=prev_action.thinking if prev_action else None,
                    cache_sticky_model_family=prev_action.model_family if prev_action else None,
                    cache_sticky_endpoint_family=prev_action.endpoint_family if prev_action else None,
                    prefix_tokens=prev_prefix_tokens,
                    expected_new_input_tokens=_estimate_tokens(user_turn),
                    seconds_since_last_turn=(
                        None if last_turn_end is None else max(0.0, time.monotonic() - last_turn_end)
                    ),
                )
                t_route0 = time.perf_counter()
                route_resp = _call_sidecar_route(
                    route_client,
                    sidecar_url,
                    route_req,
                    strong_anchor=config.strong_anchor,
                    timeout_sec=remaining_sec,
                )
                route_wall_ms = max(0.0, (time.perf_counter() - t_route0) * 1000.0)
                route_calls += 1
                clf_cost += float(route_resp.classifier_cost_usd)
                clf_latency_ms += max(
                    route_wall_ms,
                    float(route_resp.clef_latency_ms) + float(route_resp.local_latency_ms),
                )
                decision_reasons.append(route_resp.decision_reason)
                pinned_action = _resolve_execution_action(
                    config, route_resp.selected_model, route_resp.thinking
                )
                fallback_actions = [
                    _resolve_execution_action(config, fb.model_id, fb.thinking)
                    for fb in route_resp.fallback_chain
                ]
                if prev_action is not None:
                    switched_cache = (
                        pinned_action.model_id != prev_action.model_id
                        or pinned_action.endpoint_family != prev_action.endpoint_family
                    )
                    if route_resp.cache_break or switched_cache:
                        cache_break_count += 1
                if deadline - time.monotonic() <= 0.0:
                    timed_out = True
                    verify_err_msg = f"attempt timed out during route on turn {turn_idx} after {task.timeout_sec}s"
                    break

            elif arm == "shift_router_orig":
                assert shift_router_ctx is not None
                remaining_sec = deadline - time.monotonic()
                if remaining_sec <= 0.0:
                    timed_out = True
                    verify_err_msg = f"attempt timed out before judge on turn {turn_idx} after {task.timeout_sec}s"
                    break
                judge_prompt = str(shift_router_ctx["judge_prompt"])
                prompt_cap = int(shift_router_ctx["prompt_cap"])
                judge_max_tokens = int(shift_router_ctx["judge_max_tokens"])
                theta = float(shift_router_ctx["theta"])
                min_confidence = float(shift_router_ctx["min_confidence"])
                flash_max_out = config.flash_anchor.max_output_tokens
                eff_max = (
                    min(judge_max_tokens, flash_max_out)
                    if flash_max_out is not None
                    else judge_max_tokens
                )
                try:
                    judge_res = _invoke_llm_complete(
                        llm_client,
                        config.flash_anchor,
                        [{"role": "user", "content": user_turn[:prompt_cap]}],
                        system=judge_prompt,
                        max_tokens=eff_max,
                        temperature=0.0,
                        response_format={"type": "json_object"},
                        timeout_sec=remaining_sec,
                    )
                    clf_cost += float(judge_res.cost_usd)
                    clf_latency_ms += float(judge_res.latency_ms)
                    verdict = parse_shift_router_judge_reply(judge_res.text)
                except TimeoutError:
                    timed_out = True
                    verify_err_msg = f"judge timed out on turn {turn_idx} after {task.timeout_sec}s"
                    break
                except Exception:
                    verdict = None

                if deadline - time.monotonic() <= 0.0:
                    timed_out = True
                    verify_err_msg = f"attempt timed out after judge on turn {turn_idx} after {task.timeout_sec}s"
                    break

                if verdict is None:
                    sr_fast_streak = 0
                else:
                    conf = verdict.get("confidence")
                    if conf is not None and float(conf) < min_confidence:
                        sr_fast_streak = 0
                    else:
                        want_smart = decide_shift_router_tier(
                            verdict, theta, min_confidence=min_confidence
                        )
                        if want_smart:
                            sr_tier = "smart"
                            sr_fast_streak = 0
                        else:
                            if verdict.get("tier") == "fast":
                                sr_fast_streak += 1
                            else:
                                sr_fast_streak = 0
                            cache_cold = (last_turn_end is None) or (
                                (time.monotonic() - last_turn_end) > sr_idle_boundary_sec
                            )
                            if (
                                sr_tier == "smart"
                                and sr_fast_streak >= sr_downgrade_memory
                                and ((not sr_share_family) or cache_cold)
                            ):
                                sr_tier = "fast"

                pinned_action = (
                    config.strong_anchor if sr_tier == "smart" else config.flash_anchor
                )
                if prev_action is not None and (
                    pinned_action.model_id != prev_action.model_id
                    or pinned_action.endpoint_family != prev_action.endpoint_family
                ):
                    cache_break_count += 1
            else:
                assert fixed_action is not None
                pinned_action = fixed_action

            if prev_action is not None and (
                prev_action.model_family != pinned_action.model_family
                or prev_action.llm_type != pinned_action.llm_type
            ):
                history = sanitize_messages_for_transition(history, prev_action, pinned_action)

            history.append({"role": "user", "content": user_turn})
            visible_messages.append(VisibleMessage(role="user", visible=True, text=user_turn))

            pinned_key = encode_action_key((pinned_action.model_id, pinned_action.thinking))
            models_used.append(pinned_key)

            last_assistant_text = ""
            last_turn_input = 0
            last_turn_output = 0

            for _step in range(task.max_tool_steps_per_turn):
                remaining_sec = deadline - time.monotonic()
                if remaining_sec <= 0.0:
                    timed_out = True
                    verify_err_msg = f"attempt timed out before LLM step after {task.timeout_sec}s"
                    break

                active_candidates: list[ExecutionAction] = []
                seen_cand_keys: set[tuple[str, str | None]] = set()
                for cand in (pinned_action, *fallback_actions):
                    ckey = (cand.model_id, cand.thinking)
                    if ckey not in seen_cand_keys:
                        seen_cand_keys.add(ckey)
                        active_candidates.append(cand)

                res: LLMCallResult | None = None
                step_action = pinned_action
                winning_messages = history
                winning_idx = 0
                last_err: Exception | None = None

                for cand_idx, cand in enumerate(active_candidates):
                    remaining_sec = deadline - time.monotonic()
                    if remaining_sec <= 0.0:
                        timed_out = True
                        verify_err_msg = f"attempt timed out before LLM call after {task.timeout_sec}s"
                        break
                    cand_messages = sanitize_messages_for_transition(history, pinned_action, cand)
                    try:
                        res = _invoke_llm_complete(
                            llm_client,
                            cand,
                            cand_messages,
                            system=_REPLAY_SYSTEM_PROMPT,
                            tools=_REPLAY_TOOLS,
                            timeout_sec=remaining_sec,
                        )
                        step_action = cand
                        winning_messages = cand_messages
                        winning_idx = cand_idx
                        break
                    except TimeoutError:
                        timed_out = True
                        verify_err_msg = f"LLM call timed out after {task.timeout_sec}s"
                        break
                    except LLMCallError as exc:
                        last_err = exc
                        continue

                if res is not None:
                    if step_action != pinned_action:
                        if (
                            step_action.model_id != pinned_action.model_id
                            or step_action.endpoint_family != pinned_action.endpoint_family
                        ):
                            cache_break_count += 1
                        pinned_action = step_action
                        history = winning_messages
                        fallback_actions = active_candidates[winning_idx + 1 :]
                        fb_key = encode_action_key((pinned_action.model_id, pinned_action.thinking))
                        if not models_used or models_used[-1] != fb_key:
                            models_used.append(fb_key)

                    llm_calls += 1
                    exec_cost += float(res.cost_usd)
                    llm_latency_ms += float(res.latency_ms)
                    total_input_tok += int(res.input_tokens)
                    total_cached_tok += int(res.cached_tokens)
                    total_cache_write_tok += int(res.cache_write_tokens)
                    total_output_tok += int(res.output_tokens)
                    last_turn_input = int(res.input_tokens)
                    last_turn_output = int(res.output_tokens)
                    if res.text.strip():
                        last_assistant_text = res.text.strip()

                    history.append(_build_assistant_history_message(pinned_action, res))

                if timed_out:
                    break
                if res is None:
                    llm_failed_msg = str(last_err or "LLM execution failed")
                    break
                if deadline - time.monotonic() <= 0.0:
                    timed_out = True
                    verify_err_msg = f"attempt timed out after LLM call after {task.timeout_sec}s"
                    break

                if not res.tool_calls:
                    break

                for tc in res.tool_calls:
                    remaining_sec = deadline - time.monotonic()
                    if remaining_sec <= 0.0:
                        timed_out = True
                        verify_err_msg = f"attempt timed out before tool call after {task.timeout_sec}s"
                        break
                    tool_out, is_err, tool_timed_out = _execute_sandbox_tool(
                        sandbox_dir,
                        tc.name,
                        tc.arguments,
                        shell_timeout_sec=min(30.0, remaining_sec),
                    )
                    history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": tool_out,
                            "is_error": is_err,
                        }
                    )
                    if tool_timed_out or deadline - time.monotonic() <= 0.0:
                        timed_out = True
                        verify_err_msg = f"tool call timed out after {task.timeout_sec}s"
                        break
                if timed_out:
                    break

            if timed_out or llm_failed_msg is not None:
                break

            if last_assistant_text:
                visible_messages.append(
                    VisibleMessage(role="assistant", visible=True, text=last_assistant_text)
                )
            prev_action = pinned_action
            prev_prefix_tokens = (
                last_turn_input + last_turn_output
                if last_turn_input > 0
                else sum(_estimate_tokens(str(m.get("content", ""))) for m in history)
            )
            last_turn_end = time.monotonic()

        verify_rc: int | None = None
        verify_timed_out = False
        if llm_failed_msg is not None:
            verify_err_msg = llm_failed_msg
        if not timed_out and llm_failed_msg is None:
            remaining_sec = deadline - time.monotonic()
            if remaining_sec <= 0.0:
                timed_out = True
                verify_err_msg = f"attempt timed out before verify_cmd after {task.timeout_sec}s"
                verify_ms = 0.0
            else:
                t_ver0 = time.perf_counter()
                verify_timed_out, verify_rc, _v_out, v_err = _run_subprocess_with_pg_kill(
                    task.verify_cmd,
                    cwd=sandbox_dir,
                    timeout_sec=remaining_sec,
                )
                verify_ms = max(0.0, (time.perf_counter() - t_ver0) * 1000.0)
                if verify_timed_out:
                    timed_out = True
                    verify_err_msg = f"verify_cmd timed out after {task.timeout_sec}s"
                elif verify_rc != 0 and v_err.strip():
                    verify_err_msg = v_err.strip()[:400]
            e2e_wall_ms = (time.monotonic() - attempt_start) * 1000.0
        else:
            verify_ms = 0.0
            e2e_wall_ms = (time.monotonic() - attempt_start) * 1000.0

    passed = (not timed_out) and (llm_failed_msg is None) and (verify_rc == 0)
    if timed_out:
        failure_type = "timeout"
        cost_is_lower_bound = True
    elif llm_failed_msg is not None:
        failure_type = "llm_error"
        cost_is_lower_bound = False
    elif passed:
        failure_type = "value_correct"
        cost_is_lower_bound = False
    else:
        failure_type = "assertion_failed"
        cost_is_lower_bound = False

    total_cost = exec_cost + clf_cost
    e2e_latency_ms = max(e2e_wall_ms, llm_latency_ms + clf_latency_ms + verify_ms)
    cache_hit_ratio = (
        float(total_cached_tok) / float(total_input_tok) if total_input_tok > 0 else 0.0
    )

    return AttemptRecord(
        arm=arm,
        task_id=task.task_id,
        repeat_index=repeat_index,
        session_id=session_id,
        passed=passed,
        failure_type=failure_type,
        cost_is_lower_bound=cost_is_lower_bound,
        execution_cost_usd=round(exec_cost, 8),
        classifier_cost_usd=round(clf_cost, 8),
        total_cost_usd=round(total_cost, 8),
        e2e_latency_ms=round(e2e_latency_ms, 3),
        input_tokens=total_input_tok,
        cached_tokens=total_cached_tok,
        cache_write_tokens=total_cache_write_tok,
        output_tokens=total_output_tok,
        cache_hit_ratio=round(cache_hit_ratio, 6),
        route_calls=route_calls,
        llm_calls=llm_calls,
        models_used=models_used,
        decision_reasons=decision_reasons,
        escalated=False,
        cache_break_count=cache_break_count,
        verify_returncode=verify_rc,
        error_message=verify_err_msg,
    )


def _run_arm_task_repeat(
    *,
    arm: str,
    task: ReplayTask,
    repeat_index: int,
    config: LoadedConfig,
    llm_client: Any,
    route_client: Any,
    sidecar_url: str,
    shift_router_ctx: Mapping[str, Any] | None,
) -> AttemptRecord:
    session_id = f"replay-{arm}-{task.task_id}-r{repeat_index}"
    if arm == "all_flash":
        return _run_single_execution_attempt(
            arm=arm,
            task=task,
            repeat_index=repeat_index,
            session_id=session_id,
            config=config,
            llm_client=llm_client,
            route_client=route_client,
            sidecar_url=sidecar_url,
            fixed_action=config.flash_anchor,
        )
    if arm == "all_strong":
        return _run_single_execution_attempt(
            arm=arm,
            task=task,
            repeat_index=repeat_index,
            session_id=session_id,
            config=config,
            llm_client=llm_client,
            route_client=route_client,
            sidecar_url=sidecar_url,
            fixed_action=config.strong_anchor,
        )
    if arm == "fail_escalate":
        flash_rec = _run_single_execution_attempt(
            arm=arm,
            task=task,
            repeat_index=repeat_index,
            session_id=f"{session_id}-flash",
            config=config,
            llm_client=llm_client,
            route_client=route_client,
            sidecar_url=sidecar_url,
            fixed_action=config.flash_anchor,
        )
        if flash_rec.passed:
            return flash_rec.model_copy(update={"session_id": session_id})
        strong_rec = _run_single_execution_attempt(
            arm=arm,
            task=task,
            repeat_index=repeat_index,
            session_id=f"{session_id}-strong",
            config=config,
            llm_client=llm_client,
            route_client=route_client,
            sidecar_url=sidecar_url,
            fixed_action=config.strong_anchor,
        )
        comb_in = flash_rec.input_tokens + strong_rec.input_tokens
        comb_cached = flash_rec.cached_tokens + strong_rec.cached_tokens
        comb_exec = flash_rec.execution_cost_usd + strong_rec.execution_cost_usd
        comb_clf = flash_rec.classifier_cost_usd + strong_rec.classifier_cost_usd
        return AttemptRecord(
            arm=arm,
            task_id=task.task_id,
            repeat_index=repeat_index,
            session_id=session_id,
            passed=strong_rec.passed,
            failure_type=strong_rec.failure_type,
            cost_is_lower_bound=bool(
                flash_rec.cost_is_lower_bound or strong_rec.cost_is_lower_bound
            ),
            execution_cost_usd=round(comb_exec, 8),
            classifier_cost_usd=round(comb_clf, 8),
            total_cost_usd=round(comb_exec + comb_clf, 8),
            e2e_latency_ms=round(flash_rec.e2e_latency_ms + strong_rec.e2e_latency_ms, 3),
            input_tokens=comb_in,
            cached_tokens=comb_cached,
            cache_write_tokens=flash_rec.cache_write_tokens + strong_rec.cache_write_tokens,
            output_tokens=flash_rec.output_tokens + strong_rec.output_tokens,
            cache_hit_ratio=round(
                float(comb_cached) / float(comb_in) if comb_in > 0 else 0.0, 6
            ),
            route_calls=0,
            llm_calls=flash_rec.llm_calls + strong_rec.llm_calls,
            models_used=[*flash_rec.models_used, *strong_rec.models_used],
            decision_reasons=[*flash_rec.decision_reasons, *strong_rec.decision_reasons],
            escalated=True,
            cache_break_count=flash_rec.cache_break_count + strong_rec.cache_break_count,
            verify_returncode=strong_rec.verify_returncode,
            error_message=strong_rec.error_message,
        )
    if arm == "shift_router_orig":
        return _run_single_execution_attempt(
            arm=arm,
            task=task,
            repeat_index=repeat_index,
            session_id=session_id,
            config=config,
            llm_client=llm_client,
            route_client=route_client,
            sidecar_url=sidecar_url,
            shift_router_ctx=shift_router_ctx,
        )
    return _run_single_execution_attempt(
        arm=arm,
        task=task,
        repeat_index=repeat_index,
        session_id=session_id,
        config=config,
        llm_client=llm_client,
        route_client=route_client,
        sidecar_url=sidecar_url,
    )


def _aggregate_arm_metrics(
    arm: str,
    records: Sequence[AttemptRecord],
    tasks: Sequence[ReplayTask],
    repeats: int,
) -> ArmMetrics:
    attempts = len(records)
    passed_attempts = sum(1 for r in records if r.passed)
    pass_rate = float(passed_attempts) / float(attempts) if attempts > 0 else 0.0

    by_task: dict[str, list[AttemptRecord]] = {t.task_id: [] for t in tasks}
    for rec in records:
        by_task.setdefault(rec.task_id, []).append(rec)

    total_tasks = len(tasks)
    all_repeats_passed_tasks = sum(
        1
        for tid in by_task
        if len(by_task[tid]) == repeats and all(r.passed for r in by_task[tid])
    )
    all_repeats_pass_rate = (
        float(all_repeats_passed_tasks) / float(total_tasks) if total_tasks > 0 else 0.0
    )

    exec_sum = sum(r.execution_cost_usd for r in records)
    clf_sum = sum(r.classifier_cost_usd for r in records)
    total_sum = exec_sum + clf_sum
    cps = round(total_sum / float(passed_attempts), 8) if passed_attempts > 0 else None
    median_lat = (
        float(statistics.median(r.e2e_latency_ms for r in records)) if records else 0.0
    )

    tot_in = sum(r.input_tokens for r in records)
    tot_cached = sum(r.cached_tokens for r in records)
    cache_hit_ratio = float(tot_cached) / float(tot_in) if tot_in > 0 else 0.0
    timeout_count = sum(1 for r in records if r.failure_type == "timeout")
    lower_bound_count = sum(1 for r in records if r.cost_is_lower_bound)

    return ArmMetrics(
        arm=arm,
        attempts=attempts,
        passed_attempts=passed_attempts,
        pass_rate=round(pass_rate, 6),
        total_tasks=total_tasks,
        all_repeats_passed_tasks=all_repeats_passed_tasks,
        all_repeats_pass_rate=round(all_repeats_pass_rate, 6),
        execution_cost_usd=round(exec_sum, 8),
        classifier_cost_usd=round(clf_sum, 8),
        total_cost_usd=round(total_sum, 8),
        cost_per_successful_task=cps,
        median_e2e_latency_ms=round(median_lat, 3),
        cache_hit_ratio=round(cache_hit_ratio, 6),
        timeout_count=timeout_count,
        cost_lower_bound_count=lower_bound_count,
    )


def _format_replay_markdown(report: ReplayReport) -> str:
    lines: list[str] = [
        "# 3-Repeat Verifiable Replay Report",
        "",
        f"- **Tasks:** `{report.total_tasks}` | **Repeats:** `{report.repeats}`",
    ]
    if report.shift_router_ref_commit:
        lines.append(
            f"- **dsh-shift-router Reference:** `{report.shift_router_ref_commit}` "
            f"(`JUDGE_PROMPT sha256={str(report.shift_router_judge_prompt_sha256)[:16]}...`)"
        )
    lines.extend(
        [
            "",
            "| Arm | Pass Rate | All-3 Pass | Exec Cost ($) | Classifier Cost ($) | Total Cost ($) | Cost / Success ($) | Median E2E (ms) | Cache Hit Ratio | Timeouts | Lower-Bound Cost |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm_name, m in report.arms.items():
        cps_str = f"${m.cost_per_successful_task:.4f}" if m.cost_per_successful_task is not None else "N/A"
        lines.append(
            f"| `{arm_name}` | {m.passed_attempts}/{m.attempts} ({m.pass_rate:.1%}) | "
            f"{m.all_repeats_passed_tasks}/{m.total_tasks} ({m.all_repeats_pass_rate:.1%}) | "
            f"${m.execution_cost_usd:.4f} | ${m.classifier_cost_usd:.4f} | ${m.total_cost_usd:.4f} | "
            f"{cps_str} | {m.median_e2e_latency_ms:.1f} | {m.cache_hit_ratio:.1%} | "
            f"{m.timeout_count} | {m.cost_lower_bound_count} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_replay_reports(report: ReplayReport, out_report: Path) -> None:
    dest = Path(out_report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".md":
        md_path = dest
        json_path = dest.with_suffix(".json")
    else:
        json_path = dest
        md_path = dest.with_suffix(".md")
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_format_replay_markdown(report), encoding="utf-8")


def run_four_baseline_replay(
    tasks: list[ReplayTask],
    config: LoadedConfig,
    sidecar_url: str,
    repeats: int = 3,
    out_report: Path | None = None,
    *,
    llm_client: Any = None,
    route_client: Any = None,
    pricing_path: Path | None = None,
    shift_router_ref_dir: Path | None = None,
    arms: list[str] | None = None,
) -> ReplayReport:
    """Execute 3-repeat multi-turn replay across all 5 comparison arms and export JSON + Markdown reports."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if not tasks:
        raise ValueError("tasks must be non-empty")
    seen_task_ids: set[str] = set()
    for task in tasks:
        if task.task_id in seen_task_ids:
            raise ValueError(f"Duplicate task_id in replay tasks: {task.task_id!r}")
        seen_task_ids.add(task.task_id)

    selected_arms = list(ALL_REPLAY_ARMS) if arms is None else list(arms)
    if not selected_arms:
        raise ValueError("arms must be non-empty when provided")
    unknown_arms = [a for a in selected_arms if a not in ALL_REPLAY_ARMS]
    if unknown_arms:
        raise ValueError(f"Unsupported replay arms: {unknown_arms}")

    ref_dir = (
        Path(shift_router_ref_dir)
        if shift_router_ref_dir is not None
        else _default_shift_router_ref_dir()
    )
    shift_router_ctx: dict[str, Any] | None = None
    ref_commit: str | None = None
    judge_sha: str | None = None
    if "shift_router_orig" in selected_arms or ref_dir.is_dir():
        (
            ref_commit,
            judge_prompt,
            judge_sha,
            theta,
            judge_max_tokens,
            prompt_cap,
            min_confidence,
        ) = _read_shift_router_reference(ref_dir)
        shift_router_ctx = {
            "judge_prompt": judge_prompt,
            "theta": theta,
            "judge_max_tokens": judge_max_tokens,
            "prompt_cap": prompt_cap,
            "min_confidence": min_confidence,
        }

    owned_llm: MultiProtocolLLMClient | None = None
    owned_route_http: httpx.Client | None = None
    if llm_client is None:
        owned_llm = MultiProtocolLLMClient(config, pricing_path=pricing_path)
        active_llm: Any = owned_llm
    else:
        active_llm = llm_client

    if route_client is None and "adaptive_router" in selected_arms:
        owned_route_http = httpx.Client(base_url=sidecar_url, timeout=10.0)
        active_route: Any = owned_route_http
    else:
        active_route = route_client

    all_attempts: list[AttemptRecord] = []
    arm_metrics: dict[str, ArmMetrics] = {}

    try:
        for arm in selected_arms:
            arm_records: list[AttemptRecord] = []
            for task in tasks:
                for repeat_idx in range(repeats):
                    rec = _run_arm_task_repeat(
                        arm=arm,
                        task=task,
                        repeat_index=repeat_idx,
                        config=config,
                        llm_client=active_llm,
                        route_client=active_route,
                        sidecar_url=sidecar_url,
                        shift_router_ctx=shift_router_ctx,
                    )
                    arm_records.append(rec)
                    all_attempts.append(rec)
            arm_metrics[arm] = _aggregate_arm_metrics(arm, arm_records, tasks, repeats)
    finally:
        if owned_llm is not None:
            owned_llm.close()
        if owned_route_http is not None:
            owned_route_http.close()

    report = ReplayReport(
        repeats=repeats,
        total_tasks=len(tasks),
        arms=arm_metrics,
        attempts_log=all_attempts,
        shift_router_ref_commit=ref_commit,
        shift_router_judge_prompt_sha256=judge_sha,
        out_report_path=str(out_report) if out_report is not None else None,
    )
    if out_report is not None:
        _write_replay_reports(report, out_report)
    return report
