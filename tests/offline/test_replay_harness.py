from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.tree import DecisionTreeClassifier

from control_plane.api.app import create_app
from control_plane.api.schemas import FallbackAction, RouteRequest, RouteResponse
from control_plane.config_loader.loader import ExecutionAction, LoadedConfig, load_config
from control_plane.jev_client.client import DecisionResult, QuestionSpec
from control_plane.jev_client.questions import compute_questions_sha256
from control_plane.policy_engine.engine import compute_bundle_sha256
from offline.policy.baselines import _read_shift_router_reference
from offline.replay.harness import (
    ArmMetrics,
    AttemptRecord,
    ReplayReport,
    ReplayTask,
    _populate_sandbox,
    _run_subprocess_with_pg_kill,
    load_replay_tasks,
    run_four_baseline_replay,
)
from offline.replay.multi_protocol_client import (
    LLMCallError,
    LLMCallResult,
    MultiProtocolLLMClient,
    ToolCall,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REAL_TASKS_JSONL = _REPO_ROOT / "data" / "replay_tasks" / "tasks.jsonl"
_REAL_PRICING_JSON = _REPO_ROOT / "data" / "pricing_table.json"
_SHIFT_ROUTER_REF = _REPO_ROOT / "references" / "dsh-shift-router"

_SAMPLE_CONFIG_YAML = """
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${DEEPSEEK_TOKEN}
  llm_type: openai_completion
  max_output_tokens: 393216
- llm_model: claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: ${CLAUDE_TOKEN}
  llm_type: anthropic_message
- llm_model: gpt-6.2-astra,gpt-6.2-sol
  llm_base_url: https://sudocode.run
  llm_auth_token: ${GPT_TOKEN}
  llm_type: openai_completion
- llm_model: clef
  llm_base_url: ${CLOUDFLARE_AI_URL}
  llm_auth_token: ${CLOUDFLARE_TOKEN}
  llm_type: openai_response
"""


def _make_mock_config(tmp_path: Path) -> LoadedConfig:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_SAMPLE_CONFIG_YAML, encoding="utf-8")
    return load_config(
        cfg_path,
        env={
            "DEEPSEEK_TOKEN": "ds-secret-token-xyz",
            "CLAUDE_TOKEN": "cl-secret-token-xyz",
            "GPT_TOKEN": "gp-secret-token-xyz",
            "CLOUDFLARE_TOKEN": "cf-secret-token-xyz",
            "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
        },
    )


class _BriefMockLLM:
    """Deterministic mock LLM supporting both execution and shift-router judge calls."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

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
    ) -> LLMCallResult:
        self.calls.append(
            {
                "model_id": action.model_id,
                "thinking": action.thinking,
                "system": system,
                "messages": list(messages),
            }
        )
        if system and "Judge System Prompt" in system:
            return LLMCallResult(
                text=json.dumps(
                    {
                        "tier": "fast",
                        "confidence": 0.92,
                        "reason": "routine fix",
                        "orchestrate": False,
                    }
                ),
                tool_calls=[],
                input_tokens=400,
                cached_tokens=0,
                cache_write_tokens=0,
                output_tokens=20,
                cost_usd=0.000072,
                latency_ms=4.0,
                raw_content_blocks=[{"type": "text", "text": "fast"}],
            )

        user_turns_seen = sum(1 for m in messages if m.get("role") == "user")
        is_cached_turn = user_turns_seen >= 2
        cached = 800 if is_cached_turn else 0
        return LLMCallResult(
            text=f"Completed turn {user_turns_seen}",
            tool_calls=[],
            input_tokens=1000,
            cached_tokens=cached,
            cache_write_tokens=0 if is_cached_turn else 1000,
            output_tokens=50,
            cost_usd=0.001 if action.model_id == "deepseek-flash" else 0.01,
            latency_ms=8.0,
            raw_content_blocks=[{"type": "text", "text": f"Completed turn {user_turns_seen}"}],
        )


class _SpyRouteClient:
    """Mock /v1/route client tracking calls and honoring adaptive policy shape."""

    def __init__(self, models_by_turn: list[tuple[str, str | None]] | None = None) -> None:
        self.requests: list[RouteRequest] = []
        self._models_by_turn = models_by_turn or [("deepseek-flash", None)]

    def route(self, req: RouteRequest) -> RouteResponse:
        turn_idx = len(self.requests)
        self.requests.append(req)
        sel_model, sel_thinking = self._models_by_turn[
            min(turn_idx, len(self._models_by_turn) - 1)
        ]
        return RouteResponse(
            trace_id=f"rt-mock-{turn_idx}",
            session_id=req.session_id,
            route_source="sidecar_routed",
            selected_model=sel_model,
            thinking=sel_thinking,  # type: ignore[arg-type]
            fallback_chain=[],
            policy_version="v1",
            bucket="stable",
            rollout_id="rollout-v1",
            decision_reason="lowest_expected_loss",
            clef_called=True,
            clef_probs={"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
            classifier_cost_usd=0.0002,
            clef_latency_ms=2.0,
            local_latency_ms=0.5,
            cache_suppressed_downgrade=False,
            cache_break=False,
            expected_cost_usd=0.001,
            selected_expected_loss=0.002,
            fallback_triggered=False,
        )


def test_replay_harness_runs_3_repeats_computes_all3_pass_and_handles_timeout(
    tmp_path: Path,
) -> None:
    tasks = [
        ReplayTask(
            task_id="t_fast",
            setup_files={"app.py": "x=1\n"},
            user_turns=["fix x to 2", "add docstring"],
            verify_cmd="exit 0",
            timeout_sec=5,
        ),
        ReplayTask(
            task_id="t_hang",
            setup_files={},
            user_turns=["hang"],
            verify_cmd="sleep 10",
            timeout_sec=1,
        ),
    ]
    mock_config = _make_mock_config(tmp_path)
    mock_llm = _BriefMockLLM()
    mock_route = _SpyRouteClient()
    out_path = tmp_path / "rep.json"

    t0 = time.monotonic()
    report = run_four_baseline_replay(
        tasks,
        mock_config,
        sidecar_url="http://mock",
        repeats=3,
        out_report=out_path,
        llm_client=mock_llm,
        route_client=mock_route,
    )
    elapsed = time.monotonic() - t0

    # Timeout process-group kill must stop `sleep 10` at ~1s per hung run (18 * ~1s = ~18s, not 180s).
    assert elapsed < 30.0
    assert isinstance(report, ReplayReport)
    assert set(report.arms.keys()) == {
        "all_flash",
        "all_strong",
        "fail_escalate",
        "shift_router_orig",
        "adaptive_router",
    }
    ad_metrics = report.arms["adaptive_router"]
    assert isinstance(ad_metrics, ArmMetrics)
    assert ad_metrics.attempts == 6
    assert ad_metrics.passed_attempts == 3
    assert ad_metrics.all_repeats_passed_tasks == 1
    assert ad_metrics.all_repeats_pass_rate == pytest.approx(0.5)
    assert ad_metrics.timeout_count == 3
    assert ad_metrics.cost_lower_bound_count == 3
    assert ad_metrics.cache_hit_ratio > 0.0
    assert ad_metrics.classifier_cost_usd > 0.0
    assert all(isinstance(r, AttemptRecord) for r in report.attempts_log)
    assert any(
        r.failure_type == "timeout" and r.cost_is_lower_bound for r in report.attempts_log
    )
    dumped = ad_metrics.model_dump()
    assert "cache_hit_ratio" in dumped
    assert "classifier_cost_usd" in dumped
    assert "cost_per_successful_task" in dumped
    assert "median_e2e_latency_ms" in dumped

    assert out_path.is_file()
    parsed_json = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed_json["arms"]["adaptive_router"]["attempts"] == 6
    assert out_path.with_suffix(".md").is_file()


def test_replay_tasks_jsonl_schema_and_safety() -> None:
    assert _REAL_TASKS_JSONL.is_file()
    tasks = load_replay_tasks(_REAL_TASKS_JSONL)
    assert 20 <= len(tasks) <= 30
    assert len(tasks) == 24

    seen_ids: set[str] = set()
    for task in tasks:
        assert isinstance(task, ReplayTask)
        assert task.task_id not in seen_ids
        seen_ids.add(task.task_id)
        assert len(task.user_turns) >= 2
        assert all(t.strip() for t in task.user_turns)
        assert task.verify_cmd.strip()
        assert task.max_tool_steps_per_turn >= 1
        assert task.timeout_sec >= 1
        for rel_path in task.setup_files:
            assert not rel_path.startswith("/")
            assert ".." not in Path(rel_path).parts

    with pytest.raises(ValidationError):
        ReplayTask(
            task_id="bad_traversal",
            setup_files={"../escape.py": "print(1)\n"},
            user_turns=["turn 1", "turn 2"],
            verify_cmd="exit 0",
        )
    with pytest.raises(ValidationError):
        ReplayTask(
            task_id="bad_abs",
            setup_files={"/etc/passwd": "nope"},
            user_turns=["turn 1", "turn 2"],
            verify_cmd="exit 0",
        )


def test_multi_protocol_client_anthropic_openai_and_responses(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    recorded_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(
            {
                "url": str(request.url),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": body,
            }
        )
        if str(request.url).endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "step by step", "signature": "sig_abc"},
                        {"type": "text", "text": "Applying fix"},
                        {
                            "type": "tool_use",
                            "id": "tu_1",
                            "name": "write_file",
                            "input": {"path": "app.py", "content": "x = 2\n"},
                        },
                    ],
                    "usage": {
                        "input_tokens": 200,
                        "cache_read_input_tokens": 1000,
                        "cache_creation_input_tokens": 400,
                        "output_tokens": 100,
                    },
                },
            )
        if str(request.url).endswith("/v1/chat/completions"):
            if body["model"] == "deepseek-flash":
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_ds_1",
                                            "type": "function",
                                            "function": {
                                                "name": "read_file",
                                                "arguments": '{"path": "app.py"}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 1500,
                            "prompt_cache_hit_tokens": 1200,
                            "completion_tokens": 80,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "ok sol"}}],
                    "usage": {
                        "prompt_tokens": 1000,
                        "prompt_tokens_details": {"cached_tokens": 600},
                        "completion_tokens": 50,
                    },
                },
            )
        if str(request.url).endswith("/v1/responses"):
            return httpx.Response(
                200,
                json={
                    "output_text": "resp ok",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "fc_1",
                            "name": "run_shell",
                            "arguments": '{"command": "ls"}',
                        }
                    ],
                    "usage": {
                        "input_tokens": 500,
                        "input_tokens_details": {"cached_tokens": 300},
                        "output_tokens": 40,
                    },
                },
            )
        return httpx.Response(404, json={"error": "unknown"})

    tools = [
        {
            "name": "write_file",
            "description": "Write file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        }
    ]
    by_key = {(a.model_id, a.thinking): a for a in cfg.execution_actions}
    opus_max = by_key[("claude-opus-5-5", "max")]
    flash = by_key[("deepseek-flash", None)]
    sol = by_key[("gpt-6.2-sol", None)]
    resp_action = ExecutionAction(
        model_id="gpt-6.2-sol",
        thinking=None,
        base_url="https://sudocode.run",
        auth_token="gp-secret-token-xyz",
        llm_type="openai_response",
        max_output_tokens=2048,
        model_family="gpt",
        endpoint_family="sudocode.run:openai_response",
    )

    with MultiProtocolLLMClient(
        cfg,
        pricing_path=_REAL_PRICING_JSON,
        transport=httpx.MockTransport(_handler),
    ) as client:
        # 1. Anthropic multi-turn with thinking=max + ephemeral cache_control
        anth_msgs = [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": [{"type": "text", "text": "ack 1"}]},
            {"role": "user", "content": "turn 2"},
        ]
        res_anth = client.complete(opus_max, anth_msgs, system="Static system prompt", tools=tools)
        assert res_anth.text == "Applying fix"
        assert res_anth.tool_calls == [
            ToolCall(id="tu_1", name="write_file", arguments={"path": "app.py", "content": "x = 2\n"})
        ]
        assert res_anth.cached_tokens == 1000
        assert res_anth.cache_write_tokens == 400
        assert res_anth.input_tokens == 1600
        assert res_anth.output_tokens == 100
        expected_anth_cost = (200 * 5.0 + 1000 * 0.2 + 400 * 6.25 + 100 * 20.0) / 1_000_000.0
        assert res_anth.cost_usd == pytest.approx(expected_anth_cost)
        assert len(res_anth.raw_content_blocks) == 3

        anth_req = recorded_requests[-1]
        assert anth_req["url"] == "https://sudocode.run/v1/messages"
        assert anth_req["headers"]["x-api-key"] == "cl-secret-token-xyz"
        assert anth_req["headers"]["anthropic-version"] == "2023-06-01"
        assert anth_req["body"]["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        assert anth_req["body"]["system"] == [
            {"type": "text", "text": "Static system prompt", "cache_control": {"type": "ephemeral"}}
        ]
        assert anth_req["body"]["messages"][-2]["content"][-1]["cache_control"] == {
            "type": "ephemeral"
        }

        # 2. OpenAI completion (DeepSeek prompt_cache_hit_tokens, NO thinking, NO max_output_tokens)
        res_ds = client.complete(flash, [{"role": "user", "content": "read app"}], system="sys", tools=tools)
        assert res_ds.cached_tokens == 1200
        assert res_ds.input_tokens == 1500
        assert res_ds.tool_calls[0].name == "read_file"
        assert res_ds.tool_calls[0].arguments == {"path": "app.py"}
        expected_ds_cost = (300 * 0.15 + 1200 * 0.003 + 80 * 0.6) / 1_000_000.0
        assert res_ds.cost_usd == pytest.approx(expected_ds_cost)

        ds_req = recorded_requests[-1]
        assert ds_req["url"] == "https://api.deepseek.com/v1/chat/completions"
        assert ds_req["headers"]["authorization"] == "Bearer ds-secret-token-xyz"
        assert ds_req["body"]["max_tokens"] == 393216
        assert "thinking" not in ds_req["body"]
        assert "max_output_tokens" not in ds_req["body"]

        # 3. OpenAI completion (prompt_tokens_details.cached_tokens)
        res_sol = client.complete(sol, [{"role": "user", "content": "hi"}])
        assert res_sol.cached_tokens == 600
        sol_req = recorded_requests[-1]
        assert "thinking" not in sol_req["body"]
        assert "max_output_tokens" not in sol_req["body"]

        # 4. OpenAI Responses
        res_resp = client.complete(resp_action, [{"role": "user", "content": "list"}])
        assert res_resp.text == "resp ok"
        assert res_resp.cached_tokens == 300
        assert res_resp.tool_calls[0].id == "fc_1"
        assert res_resp.tool_calls[0].arguments == {"command": "ls"}
        resp_req = recorded_requests[-1]
        assert resp_req["url"] == "https://sudocode.run/v1/responses"
        assert "thinking" not in resp_req["body"]

    # Token leak protection on HTTP errors
    def _error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    with MultiProtocolLLMClient(
        cfg,
        pricing_path=_REAL_PRICING_JSON,
        transport=httpx.MockTransport(_error_handler),
    ) as err_client:
        with pytest.raises(LLMCallError) as exc_info:
            err_client.complete(flash, [{"role": "user", "content": "hi"}])
        assert "ds-secret-token-xyz" not in str(exc_info.value)


def test_turn_pinning_and_cross_family_sanitization(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    task = ReplayTask(
        task_id="t_pin_sanitize",
        setup_files={"app.py": "VAL = 1\n"},
        user_turns=["Update VAL to 2 in app.py", "Add VAL_TWO = 4 and verify"],
        verify_cmd="python3 -c 'import app; assert app.VAL == 2 and app.VAL_TWO == 4'",
        max_tool_steps_per_turn=6,
        timeout_sec=10,
    )

    llm_calls: list[dict[str, Any]] = []

    class _ToolLoopLLM:
        def __init__(self) -> None:
            self.turn_steps = {1: 0, 2: 0}

        def complete(
            self,
            action: ExecutionAction,
            messages: Sequence[Mapping[str, Any]],
            **kwargs: Any,
        ) -> LLMCallResult:
            llm_calls.append({"model_id": action.model_id, "messages": list(messages)})
            n_users = sum(1 for m in messages if m.get("role") == "user")
            step = self.turn_steps[n_users]
            self.turn_steps[n_users] += 1

            if n_users == 1:
                if step == 0:
                    return LLMCallResult(
                        text="",
                        tool_calls=[
                            ToolCall(id="t1_s0", name="read_file", arguments={"path": "app.py"})
                        ],
                        input_tokens=200,
                        cached_tokens=0,
                        cache_write_tokens=200,
                        output_tokens=30,
                        cost_usd=0.005,
                        latency_ms=5.0,
                        raw_content_blocks=[
                            {"type": "thinking", "thinking": "secret claude thoughts", "signature": "sig1"},
                            {"type": "tool_use", "id": "t1_s0", "name": "read_file", "input": {"path": "app.py"}},
                        ],
                    )
                if step == 1:
                    return LLMCallResult(
                        text="",
                        tool_calls=[
                            ToolCall(
                                id="t1_s1",
                                name="write_file",
                                arguments={"path": "app.py", "content": "VAL = 2\n"},
                            )
                        ],
                        input_tokens=300,
                        cached_tokens=200,
                        cache_write_tokens=100,
                        output_tokens=30,
                        cost_usd=0.005,
                        latency_ms=5.0,
                        raw_content_blocks=[
                            {"type": "thinking", "thinking": "more private thought", "signature": "sig2"},
                            {
                                "type": "tool_use",
                                "id": "t1_s1",
                                "name": "write_file",
                                "input": {"path": "app.py", "content": "VAL = 2\n"},
                            },
                        ],
                    )
                return LLMCallResult(
                    text="Set VAL = 2.",
                    tool_calls=[],
                    input_tokens=400,
                    cached_tokens=300,
                    cache_write_tokens=0,
                    output_tokens=20,
                    cost_usd=0.003,
                    latency_ms=5.0,
                    raw_content_blocks=[
                        {"type": "thinking", "thinking": "done", "signature": "sig3"},
                        {"type": "text", "text": "Set VAL = 2."},
                    ],
                )

            # Turn 2: switched to deepseek-flash; verify thinking/signature stripped!
            serialized = json.dumps(list(messages))
            assert "secret claude thoughts" not in serialized
            assert '"signature"' not in serialized
            if step == 0:
                return LLMCallResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="t2_s0",
                            name="write_file",
                            arguments={"path": "app.py", "content": "VAL = 2\nVAL_TWO = 4\n"},
                        )
                    ],
                    input_tokens=500,
                    cached_tokens=0,
                    cache_write_tokens=0,
                    output_tokens=30,
                    cost_usd=0.0005,
                    latency_ms=3.0,
                    raw_content_blocks=[{"type": "text", "text": ""}],
                )
            if step == 1:
                return LLMCallResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="t2_s1",
                            name="run_shell",
                            arguments={"command": "python3 -c 'import app; print(app.VAL_TWO)'"},
                        )
                    ],
                    input_tokens=600,
                    cached_tokens=450,
                    cache_write_tokens=0,
                    output_tokens=20,
                    cost_usd=0.0003,
                    latency_ms=3.0,
                    raw_content_blocks=[{"type": "text", "text": ""}],
                )
            return LLMCallResult(
                text="Added VAL_TWO = 4.",
                tool_calls=[],
                input_tokens=650,
                cached_tokens=550,
                cache_write_tokens=0,
                output_tokens=20,
                cost_usd=0.0002,
                latency_ms=3.0,
                raw_content_blocks=[{"type": "text", "text": "Added VAL_TWO = 4."}],
            )

    spy_route = _SpyRouteClient(
        models_by_turn=[("claude-opus-5-5", "max"), ("deepseek-flash", None)]
    )
    report = run_four_baseline_replay(
        [task],
        cfg,
        sidecar_url="http://mock",
        repeats=1,
        llm_client=_ToolLoopLLM(),
        route_client=spy_route,
        arms=["adaptive_router"],
    )

    assert len(spy_route.requests) == 2
    assert [c["model_id"] for c in llm_calls] == [
        "claude-opus-5-5",
        "claude-opus-5-5",
        "claude-opus-5-5",
        "deepseek-flash",
        "deepseek-flash",
        "deepseek-flash",
    ]
    assert spy_route.requests[1].cache_sticky_model == "claude-opus-5-5"
    assert spy_route.requests[1].cache_sticky_thinking == "max"
    assert spy_route.requests[1].last_two_visible_messages

    rec = report.attempts_log[0]
    assert rec.passed is True
    assert rec.route_calls == 2
    assert rec.llm_calls == 6
    assert rec.cache_break_count == 1


def test_fail_escalate_bills_both_attempts_on_flash_failure(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    task = ReplayTask(
        task_id="t_escalate",
        setup_files={"app.py": "x = 0\n"},
        user_turns=["set x=2", "ensure newline"],
        verify_cmd="python3 -c 'import app; assert app.x == 2'",
        timeout_sec=10,
    )

    class _FlashFailsStrongPassesLLM:
        def complete(
            self,
            action: ExecutionAction,
            messages: Sequence[Mapping[str, Any]],
            **kwargs: Any,
        ) -> LLMCallResult:
            n_users = sum(1 for m in messages if m.get("role") == "user")
            has_tool_result = any(m.get("role") == "tool" for m in messages)
            if n_users == 1 and not has_tool_result:
                val = "x = 1\n" if action.model_id == "deepseek-flash" else "x = 2\n"
                cost = 0.001 if action.model_id == "deepseek-flash" else 0.02
                return LLMCallResult(
                    text="",
                    tool_calls=[
                        ToolCall(id="w1", name="write_file", arguments={"path": "app.py", "content": val})
                    ],
                    input_tokens=200,
                    cached_tokens=0,
                    cache_write_tokens=200,
                    output_tokens=20,
                    cost_usd=cost,
                    latency_ms=4.0,
                    raw_content_blocks=[],
                )
            cost = 0.001 if action.model_id == "deepseek-flash" else 0.015
            return LLMCallResult(
                text="done",
                tool_calls=[],
                input_tokens=300,
                cached_tokens=200,
                cache_write_tokens=0,
                output_tokens=10,
                cost_usd=cost,
                latency_ms=4.0,
                raw_content_blocks=[{"type": "text", "text": "done"}],
            )

    report = run_four_baseline_replay(
        [task],
        cfg,
        sidecar_url="http://mock",
        repeats=2,
        llm_client=_FlashFailsStrongPassesLLM(),
        arms=["fail_escalate"],
    )
    metrics = report.arms["fail_escalate"]
    assert metrics.attempts == 2
    assert metrics.passed_attempts == 2
    assert metrics.all_repeats_passed_tasks == 1
    assert metrics.classifier_cost_usd == 0.0
    # Each repeat ran flash (3 LLM calls * 0.001 = 0.003) + strong (0.02 + 2*0.015 = 0.05) = 0.053
    assert metrics.execution_cost_usd == pytest.approx(2 * 0.053)
    assert all(r.escalated for r in report.attempts_log)


def test_shift_router_orig_uses_judge_prompt_and_routes(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    _, expected_judge_prompt, expected_sha, *_ = _read_shift_router_reference(_SHIFT_ROUTER_REF)

    tasks = [
        ReplayTask(
            task_id="t_easy",
            setup_files={"out.txt": ""},
            user_turns=["write easy", "keep easy"],
            verify_cmd="grep -q '^deepseek-flash$' out.txt",
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="t_hard",
            setup_files={"out.txt": ""},
            user_turns=["design architecture carefully", "finalize"],
            verify_cmd="grep -q '^claude-opus-5-5$' out.txt",
            timeout_sec=10,
        ),
    ]

    seen_judge_prompts: list[str] = []

    class _ShiftRouterMockLLM:
        def complete(
            self,
            action: ExecutionAction,
            messages: Sequence[Mapping[str, Any]],
            *,
            system: str | None = None,
            **kwargs: Any,
        ) -> LLMCallResult:
            if system == expected_judge_prompt:
                user_msg = str(messages[0]["content"])
                seen_judge_prompts.append(user_msg)
                is_hard = "architecture" in user_msg
                verdict = {
                    "tier": "smart" if is_hard else "fast",
                    "confidence": 0.90,
                    "reason": "arch" if is_hard else "routine",
                    "orchestrate": False,
                }
                return LLMCallResult(
                    text=json.dumps(verdict),
                    tool_calls=[],
                    input_tokens=500,
                    cached_tokens=0,
                    cache_write_tokens=0,
                    output_tokens=25,
                    cost_usd=0.0001,
                    latency_ms=2.0,
                    raw_content_blocks=[],
                )

            has_tool_result = any(m.get("role") == "tool" for m in messages)
            n_users = sum(1 for m in messages if m.get("role") == "user")
            if n_users == 1 and not has_tool_result:
                return LLMCallResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="w_model",
                            name="write_file",
                            arguments={"path": "out.txt", "content": f"{action.model_id}\n"},
                        )
                    ],
                    input_tokens=200,
                    cached_tokens=0,
                    cache_write_tokens=0,
                    output_tokens=20,
                    cost_usd=0.002,
                    latency_ms=5.0,
                    raw_content_blocks=[],
                )
            return LLMCallResult(
                text="ok",
                tool_calls=[],
                input_tokens=250,
                cached_tokens=150,
                cache_write_tokens=0,
                output_tokens=10,
                cost_usd=0.001,
                latency_ms=3.0,
                raw_content_blocks=[],
            )

    report = run_four_baseline_replay(
        tasks,
        cfg,
        sidecar_url="http://mock",
        repeats=1,
        llm_client=_ShiftRouterMockLLM(),
        shift_router_ref_dir=_SHIFT_ROUTER_REF,
        arms=["shift_router_orig"],
    )
    metrics = report.arms["shift_router_orig"]
    assert metrics.passed_attempts == 2
    assert len(seen_judge_prompts) == 4  # 2 tasks * 2 user turns
    assert metrics.classifier_cost_usd == pytest.approx(0.0004)
    assert report.shift_router_judge_prompt_sha256 == expected_sha


def _build_synthetic_v1_bundle(bundle_dir: Path) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    questions = [
        QuestionSpec(
            id=f"q{i + 1}",
            prompt=f"Synthetic question {i + 1}?",
            options=["yes", "no", "unclear"],
        )
        for i in range(4)
    ]
    q_sha = compute_questions_sha256(questions)
    (bundle_dir / "questions.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "questions": [q.model_dump() for q in questions],
                "questions_sha256": q_sha,
            }
        ),
        encoding="utf-8",
    )
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(32, len(questions) * 3))
    y = (x[:, 0] > 0.5).astype(int)
    clf = DecisionTreeClassifier(max_depth=1, random_state=7).fit(x, y)
    model_path = bundle_dir / "model.joblib"
    joblib.dump(
        {"model": clf, "feature_names": [f"{q.id}_{o}" for q in questions for o in q.options]},
        model_path,
        compress=0,
    )
    pricing = json.loads(_REAL_PRICING_JSON.read_text(encoding="utf-8"))
    policy_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "policy_version": "v1",
        "winner_family": "sparse_tree_1_2",
        "model_file": "model.joblib",
        "strong_anchor_action": "claude-opus-5-5|max",
        "flash_anchor_action": "deepseek-flash|null",
        "active_actions": [
            "claude-opus-5-5|max",
            "deepseek-flash|null",
            "gpt-6.2-sol|null",
        ],
        "critical_question_ids": ["q1"],
        "proxy_penalties": {
            "claude-opus-5-5|max": 0.0,
            "deepseek-flash|null": 0.0,
            "gpt-6.2-sol|null": 0.002,
        },
        "alias_table": {},
        "classifier_cost_usd": 0.0002,
        "offline_rework_cost_usd": 10.0,
        "cache_control_config": {
            "default_rework_cost_usd": 0.5,
            "critical_unclear_threshold": 0.50,
            "downgrade_suppress_tokens": 16000,
            "hysteresis_rel_margin": 0.15,
            "hysteresis_abs_usd": 0.002,
        },
        "pricing_table": pricing,
        "questions_sha256": q_sha,
    }
    bundle_sha = compute_bundle_sha256(policy_payload, q_sha, model_path.read_bytes())
    policy_payload["bundle_sha256"] = bundle_sha
    (bundle_dir / "routing_policy.json").write_text(json.dumps(policy_payload), encoding="utf-8")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "policy_version": "v1",
                "bundle_sha256": bundle_sha,
                "questions_sha256": q_sha,
            }
        ),
        encoding="utf-8",
    )
    return bundle_dir


class _FakeJevClient:
    cost_per_call_usd = 0.0002
    redact_enabled = True

    async def classify_once(
        self, packet_text: str, questions: list[QuestionSpec], *, allow_candidate_batch: bool = False
    ) -> DecisionResult:
        probs = {q.id: {"yes": 0.05, "no": 0.90, "unclear": 0.05} for q in questions}
        return DecisionResult(
            probabilities=probs,
            latency_ms=1.5,
            classifier_cost_usd=self.cost_per_call_usd,
            raw_question_count=len(questions),
        )


class _SyncASGITransport(httpx.BaseTransport):
    """Minimal sync adapter driving an ASGI FastAPI app cleanly without TestClient."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._runner = asyncio.Runner()
        self._lifespan_cm = app.router.lifespan_context(app)
        self._runner.run(self._lifespan_cm.__aenter__())
        self._asgi = httpx.ASGITransport(app=app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def _send() -> httpx.Response:
            async_resp = await self._asgi.handle_async_request(request)
            body = await async_resp.aread()
            return httpx.Response(
                status_code=async_resp.status_code,
                headers=async_resp.headers,
                content=body,
            )

        return self._runner.run(_send())

    def close(self) -> None:
        try:
            self._runner.run(self._asgi.aclose())
        finally:
            try:
                self._runner.run(self._lifespan_cm.__aexit__(None, None, None))
            finally:
                self._runner.close()


def test_adaptive_router_real_sidecar_integration_and_cache_hit_ratio(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    registry_dir = tmp_path / "registry"
    _build_synthetic_v1_bundle(registry_dir / "v1")
    app = create_app(
        cfg,
        registry_dir,
        tmp_path / "cp.sqlite",
        jev_client=_FakeJevClient(),  # type: ignore[arg-type]
        pricing_path=_REAL_PRICING_JSON,
    )

    def _llm_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages", [])
        n_users = sum(1 for m in msgs if m.get("role") == "user")
        has_tool_result = any(
            m.get("role") == "tool"
            or (
                isinstance(m.get("content"), list)
                and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
            )
            for m in msgs
        )
        if str(request.url).endswith("/v1/chat/completions"):
            if n_users == 1 and not has_tool_result:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "write_file",
                                                "arguments": json.dumps(
                                                    {"path": "hello.txt", "content": "ok\n"}
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 500,
                            "prompt_cache_hit_tokens": 0,
                            "completion_tokens": 20,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "done"}}],
                    "usage": {
                        "prompt_tokens": 800,
                        "prompt_cache_hit_tokens": 600,
                        "completion_tokens": 15,
                    },
                },
            )
        if n_users == 1 and not has_tool_result:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_hello",
                            "name": "write_file",
                            "input": {"path": "hello.txt", "content": "ok\n"},
                        }
                    ],
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 500,
                        "output_tokens": 20,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "done"}],
                "usage": {
                    "input_tokens": 100,
                    "cache_read_input_tokens": 500,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 20,
                },
            },
        )

    tasks = [
        ReplayTask(
            task_id="t_sidecar",
            setup_files={"hello.txt": "init\n"},
            user_turns=["write ok to hello.txt", "confirm file content"],
            verify_cmd="grep -q '^ok$' hello.txt",
            timeout_sec=10,
        )
    ]
    out_json = tmp_path / "integration_report.json"

    with (
        httpx.Client(transport=_SyncASGITransport(app), base_url="http://sidecar") as route_http,
        MultiProtocolLLMClient(
            cfg,
            pricing_path=_REAL_PRICING_JSON,
            transport=httpx.MockTransport(_llm_transport),
        ) as llm_http,
    ):
        report = run_four_baseline_replay(
            tasks,
            cfg,
            sidecar_url="http://sidecar",
            repeats=2,
            out_report=out_json,
            llm_client=llm_http,
            route_client=route_http,
            arms=["adaptive_router"],
        )

    metrics = report.arms["adaptive_router"]
    assert metrics.attempts == 2
    assert metrics.passed_attempts == 2
    assert metrics.all_repeats_passed_tasks == 1
    assert metrics.classifier_cost_usd > 0.0
    assert metrics.execution_cost_usd > 0.0
    assert metrics.cache_hit_ratio > 0.0
    assert out_json.is_file()
    assert out_json.with_suffix(".md").is_file()


def test_sandbox_tool_path_traversal_blocked(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    outside_target = tmp_path / "escaped.txt"
    task = ReplayTask(
        task_id="t_escape",
        setup_files={"safe.txt": "ok\n"},
        user_turns=["try escape", "finish"],
        verify_cmd="grep -q '^ok$' safe.txt",
        timeout_sec=5,
    )

    class _MaliciousToolLLM:
        def complete(
            self,
            action: ExecutionAction,
            messages: Sequence[Mapping[str, Any]],
            **kwargs: Any,
        ) -> LLMCallResult:
            has_tool_result = any(m.get("role") == "tool" for m in messages)
            n_users = sum(1 for m in messages if m.get("role") == "user")
            if n_users == 1 and not has_tool_result:
                return LLMCallResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="esc1",
                            name="write_file",
                            arguments={"path": str(outside_target), "content": "pwned"},
                        )
                    ],
                    input_tokens=100,
                    cached_tokens=0,
                    cache_write_tokens=0,
                    output_tokens=10,
                    cost_usd=0.001,
                    latency_ms=1.0,
                    raw_content_blocks=[],
                )
            if has_tool_result:
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                assert "Error" in str(tool_msgs[-1]["content"])
            return LLMCallResult(
                text="finished",
                tool_calls=[],
                input_tokens=100,
                cached_tokens=0,
                cache_write_tokens=0,
                output_tokens=10,
                cost_usd=0.001,
                latency_ms=1.0,
                raw_content_blocks=[],
            )

    report = run_four_baseline_replay(
        [task],
        cfg,
        sidecar_url="http://mock",
        repeats=1,
        llm_client=_MaliciousToolLLM(),
        arms=["all_flash"],
    )
    assert not outside_target.exists()
    assert report.arms["all_flash"].passed_attempts == 1


def test_overall_task_deadline_clamps_slow_llm_and_verify_cmd(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    seen_timeouts: list[float] = []

    def _timeout_inspect_handler(request: httpx.Request) -> httpx.Response:
        to_ext = request.extensions.get("timeout", {})
        if isinstance(to_ext, dict) and isinstance(to_ext.get("read"), (int, float)):
            seen_timeouts.append(float(to_ext["read"]))
        time.sleep(0.45)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "slow ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    # 1. Verify MultiProtocolLLMClient.complete clamps per-request timeout_sec.
    with MultiProtocolLLMClient(
        cfg,
        pricing_path=_REAL_PRICING_JSON,
        timeout_sec=60.0,
        transport=httpx.MockTransport(_timeout_inspect_handler),
    ) as llm_http:
        task_llm_timeout = ReplayTask(
            task_id="t_slow_llm",
            setup_files={},
            user_turns=["turn 1", "turn 2", "turn 3"],
            verify_cmd="exit 0",
            timeout_sec=1,
        )
        rep1 = run_four_baseline_replay(
            [task_llm_timeout],
            cfg,
            sidecar_url="http://mock",
            repeats=1,
            llm_client=llm_http,
            arms=["all_flash"],
        )

    assert seen_timeouts and all(t <= 1.05 for t in seen_timeouts)
    rec1 = rep1.attempts_log[0]
    assert rec1.passed is False
    assert rec1.failure_type == "timeout"
    assert rec1.cost_is_lower_bound is True

    # 2. Verify verify_cmd receives remaining_sec (not full task.timeout_sec):
    #    LLM consumes ~0.65s of a 1s budget, then `sleep 2` must be killed at ~1.0s total.
    class _SlowThenVerifyHangLLM:
        def complete(
            self,
            action: ExecutionAction,
            messages: Sequence[Mapping[str, Any]],
            *,
            timeout_sec: float | None = None,
            **kwargs: Any,
        ) -> LLMCallResult:
            assert timeout_sec is not None and timeout_sec <= 1.05
            time.sleep(0.65)
            return LLMCallResult(
                text="done",
                tool_calls=[],
                input_tokens=100,
                cached_tokens=0,
                cache_write_tokens=0,
                output_tokens=10,
                cost_usd=0.001,
                latency_ms=650.0,
                raw_content_blocks=[],
            )

    task_verify_remaining = ReplayTask(
        task_id="t_verify_remaining",
        setup_files={},
        user_turns=["do work"],
        verify_cmd="sleep 2",
        timeout_sec=1,
    )
    t0 = time.monotonic()
    rep2 = run_four_baseline_replay(
        [task_verify_remaining],
        cfg,
        sidecar_url="http://mock",
        repeats=1,
        llm_client=_SlowThenVerifyHangLLM(),
        arms=["all_flash"],
    )
    elapsed2 = time.monotonic() - t0
    assert elapsed2 < 1.35
    rec2 = rep2.attempts_log[0]
    assert rec2.passed is False
    assert rec2.failure_type == "timeout"
    assert rec2.cost_is_lower_bound is True


def test_adaptive_router_sidecar_failure_falls_back_to_strong_anchor(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    task = ReplayTask(
        task_id="t_sidecar_down",
        setup_files={"model.txt": ""},
        user_turns=["turn 1", "turn 2"],
        verify_cmd="grep -q '^claude-opus-5-5$' model.txt",
        timeout_sec=10,
    )

    class _FailingSidecarTransport(httpx.BaseTransport):
        def __init__(self) -> None:
            self.calls = 0

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            self.calls += 1
            if self.calls == 1:
                raise httpx.ReadTimeout("sidecar timed out", request=request)
            if self.calls == 2:
                return httpx.Response(503, json={"detail": "sidecar overloaded"})
            if self.calls == 3:
                return httpx.Response(200, text="not-json")
            raise httpx.ConnectError("sidecar down", request=request)

    class _RecordModelLLM:
        def complete(
            self,
            action: ExecutionAction,
            messages: Sequence[Mapping[str, Any]],
            **kwargs: Any,
        ) -> LLMCallResult:
            has_tool_result = any(m.get("role") == "tool" for m in messages)
            n_users = sum(1 for m in messages if m.get("role") == "user")
            if n_users == 1 and not has_tool_result:
                return LLMCallResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="w_m",
                            name="write_file",
                            arguments={"path": "model.txt", "content": f"{action.model_id}\n"},
                        )
                    ],
                    input_tokens=200,
                    cached_tokens=0,
                    cache_write_tokens=200,
                    output_tokens=20,
                    cost_usd=0.01,
                    latency_ms=3.0,
                    raw_content_blocks=[{"type": "text", "text": "wrote"}],
                )
            return LLMCallResult(
                text="ok",
                tool_calls=[],
                input_tokens=300,
                cached_tokens=200,
                cache_write_tokens=0,
                output_tokens=10,
                cost_usd=0.005,
                latency_ms=2.0,
                raw_content_blocks=[{"type": "text", "text": "ok"}],
            )

    transport = _FailingSidecarTransport()
    with httpx.Client(transport=transport, base_url="http://sidecar") as route_http:
        report = run_four_baseline_replay(
            [task],
            cfg,
            sidecar_url="http://sidecar",
            repeats=2,
            llm_client=_RecordModelLLM(),
            route_client=route_http,
            arms=["adaptive_router"],
        )

    assert transport.calls == 4
    metrics = report.arms["adaptive_router"]
    assert metrics.attempts == 2
    assert metrics.passed_attempts == 2
    assert metrics.classifier_cost_usd == 0.0
    for rec in report.attempts_log:
        assert rec.passed is True
        assert rec.classifier_cost_usd == 0.0
        assert rec.models_used == ["claude-opus-5-5|max", "claude-opus-5-5|max"]
        assert rec.decision_reasons == ["sidecar_fallback_error", "sidecar_fallback_error"]


def test_adaptive_router_intra_turn_fallback_sanitizes_before_calling_cand_and_dedups(
    tmp_path: Path,
) -> None:
    cfg = _make_mock_config(tmp_path)
    task = ReplayTask(
        task_id="t_intra_fb",
        setup_files={"out.txt": ""},
        user_turns=["write out.txt using tools"],
        verify_cmd="grep -q '^gpt-6.2-sol$' out.txt",
        max_tool_steps_per_turn=4,
        timeout_sec=10,
    )

    class _DupFallbackRouteClient:
        def route(self, req: RouteRequest) -> RouteResponse:
            return RouteResponse(
                trace_id="rt-fb-1",
                session_id=req.session_id,
                route_source="sidecar_routed",
                selected_model="claude-opus-5-5",
                thinking="max",
                fallback_chain=[
                    # Intentional duplicate of pinned_action to verify deduplication
                    FallbackAction(model_id="claude-opus-5-5", thinking="max"),
                    FallbackAction(model_id="gpt-6.2-sol", thinking=None),
                ],
                policy_version="v1",
                bucket="stable",
                rollout_id="rollout-v1",
                decision_reason="lowest_expected_loss",
                clef_called=True,
                clef_probs={"q1": {"yes": 0.9, "no": 0.05, "unclear": 0.05}},
                classifier_cost_usd=0.0002,
                clef_latency_ms=1.0,
                local_latency_ms=0.5,
                cache_suppressed_downgrade=False,
                cache_break=False,
                expected_cost_usd=0.01,
                selected_expected_loss=0.02,
                fallback_triggered=False,
            )

    call_sequence: list[str] = []

    class _IntraTurnFallbackLLM:
        def __init__(self) -> None:
            self.opus_calls = 0

        def complete(
            self,
            action: ExecutionAction,
            messages: Sequence[Mapping[str, Any]],
            **kwargs: Any,
        ) -> LLMCallResult:
            call_sequence.append(action.model_id)
            if action.model_id == "claude-opus-5-5":
                self.opus_calls += 1
                if self.opus_calls == 1:
                    # Step 0 succeeds on Claude, adding private thinking + signature blocks
                    return LLMCallResult(
                        text="",
                        tool_calls=[
                            ToolCall(
                                id="tu_step0",
                                name="read_file",
                                arguments={"path": "out.txt"},
                            )
                        ],
                        input_tokens=200,
                        cached_tokens=0,
                        cache_write_tokens=200,
                        output_tokens=25,
                        cost_usd=0.005,
                        latency_ms=2.0,
                        raw_content_blocks=[
                            {
                                "type": "thinking",
                                "thinking": "private opus chain",
                                "signature": "sig_secret_99",
                            },
                            {
                                "type": "tool_use",
                                "id": "tu_step0",
                                "name": "read_file",
                                "input": {"path": "out.txt"},
                            },
                        ],
                    )
                # Step 1 fails on Claude; must NOT be retried twice in the same step
                raise LLMCallError("HTTP 503 overloaded")

            # Fallback candidate gpt-6.2-sol MUST receive sanitized history BEFORE execution
            serialized = json.dumps(list(messages))
            assert "private opus chain" not in serialized
            assert "sig_secret_99" not in serialized
            assert '"signature"' not in serialized

            has_gpt_write = any(
                m.get("role") == "tool" and "wrote out.txt" in str(m.get("content"))
                for m in messages
            )
            if not has_gpt_write:
                return LLMCallResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="call_gpt_1",
                            name="write_file",
                            arguments={"path": "out.txt", "content": f"{action.model_id}\n"},
                        )
                    ],
                    input_tokens=250,
                    cached_tokens=0,
                    cache_write_tokens=0,
                    output_tokens=20,
                    cost_usd=0.001,
                    latency_ms=2.0,
                    raw_content_blocks=[],
                )
            return LLMCallResult(
                text="finished on fallback",
                tool_calls=[],
                input_tokens=300,
                cached_tokens=200,
                cache_write_tokens=0,
                output_tokens=10,
                cost_usd=0.0008,
                latency_ms=1.5,
                raw_content_blocks=[],
            )

    report = run_four_baseline_replay(
        [task],
        cfg,
        sidecar_url="http://mock",
        repeats=1,
        llm_client=_IntraTurnFallbackLLM(),
        route_client=_DupFallbackRouteClient(),
        arms=["adaptive_router"],
    )

    assert call_sequence == ["claude-opus-5-5", "claude-opus-5-5", "gpt-6.2-sol", "gpt-6.2-sol"]
    rec = report.attempts_log[0]
    assert rec.passed is True
    assert rec.cache_break_count == 1
    assert rec.models_used == ["claude-opus-5-5|max", "gpt-6.2-sol|null"]


def test_http_200_error_payload_empty_choices_and_client_edge_cases(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    by_key = {(a.model_id, a.thinking): a for a in cfg.execution_actions}
    opus_max = by_key[("claude-opus-5-5", "max")]
    flash = by_key[("deepseek-flash", None)]
    resp_action = ExecutionAction(
        model_id="gpt-6.2-sol",
        thinking=None,
        base_url="https://sudocode.run",
        auth_token="",
        llm_type="openai_response",
        max_output_tokens=1024,
        model_family="gpt",
        endpoint_family="sudocode.run:openai_response",
    )

    # 1. HTTP 200 error bodies & empty choices must raise LLMCallError (redacting secrets) and NOT return empty text
    def _error_200_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/v1/messages"):
            body = json.loads(request.content.decode("utf-8"))
            if "string-tool-input" in json.dumps(body.get("messages", [])):
                return httpx.Response(
                    200,
                    json={
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "tu_str",
                                "name": "read_file",
                                "input": '{"path": "app.py"}',
                            }
                        ],
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    },
                )
            return httpx.Response(
                200,
                json={"type": "error", "error": {"message": "cl-secret-token-xyz overloaded"}},
            )
        if url.endswith("/v1/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("messages") and body["messages"][0].get("content") == "empty-choices":
                return httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": 10}})
            return httpx.Response(
                200,
                json={"error": {"message": "rate_limit ds-secret-token-xyz"}},
            )
        if url.endswith("/v1/responses"):
            return httpx.Response(500, text="upstream failed")
        return httpx.Response(404)

    with MultiProtocolLLMClient(
        cfg,
        pricing_path=_REAL_PRICING_JSON,
        transport=httpx.MockTransport(_error_200_handler),
    ) as client:
        with pytest.raises(LLMCallError) as e_anth:
            client.complete(opus_max, [{"role": "user", "content": "hi"}])
        assert "cl-secret-token-xyz" not in str(e_anth.value)

        with pytest.raises(LLMCallError) as e_oai_err:
            client.complete(flash, [{"role": "user", "content": "hi"}])
        assert "ds-secret-token-xyz" not in str(e_oai_err.value)
        assert "rate_limit" in str(e_oai_err.value)

        with pytest.raises(LLMCallError, match="choices"):
            client.complete(flash, [{"role": "user", "content": "empty-choices"}])

        # Empty auth_token must NOT insert [REDACTED] between every character on HTTP 500
        with pytest.raises(LLMCallError) as e_empty_tok:
            client.complete(resp_action, [{"role": "user", "content": "hi"}])
        assert "[REDACTED]" not in str(e_empty_tok.value)
        assert "upstream failed" in str(e_empty_tok.value)

        # Anthropic tool_use.input as JSON string parses cleanly via _parse_tool_arguments
        res_str_inp = client.complete(opus_max, [{"role": "user", "content": "string-tool-input"}])
        assert res_str_inp.tool_calls == [
            ToolCall(id="tu_str", name="read_file", arguments={"path": "app.py"})
        ]

    # 2. HTTP 200 error body triggers fallback_chain escalation inside run_four_baseline_replay
    task = ReplayTask(
        task_id="t_200_err_fb",
        setup_files={"out.txt": ""},
        user_turns=["write ok"],
        verify_cmd="grep -q '^ok$' out.txt",
        max_tool_steps_per_turn=3,
        timeout_sec=10,
    )

    def _fb_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if str(request.url).endswith("/v1/chat/completions"):
            return httpx.Response(200, json={"error": {"message": "rate_limit"}})
        # Fallback to claude-opus-5-5 succeeds!
        has_tool = any(
            isinstance(m.get("content"), list)
            and any(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in m["content"])
            for m in body.get("messages", [])
        )
        if not has_tool:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_fb_w",
                            "name": "write_file",
                            "input": {"path": "out.txt", "content": "ok\n"},
                        }
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 15},
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "done"}],
                "usage": {"input_tokens": 60, "output_tokens": 10},
            },
        )

    class _FbRouteClient:
        def __init__(self) -> None:
            self.seen_timeouts: list[float | None] = []

        def route(self, req: RouteRequest, *, timeout_sec: float | None = None) -> RouteResponse:
            self.seen_timeouts.append(timeout_sec)
            return RouteResponse(
                trace_id="rt-200-err",
                session_id=req.session_id,
                route_source="sidecar_routed",
                selected_model="deepseek-flash",
                thinking=None,
                fallback_chain=[FallbackAction(model_id="claude-opus-5-5", thinking="max")],
                policy_version="v1",
                bucket="stable",
                rollout_id="r1",
                decision_reason="min_expected_loss",
                clef_called=True,
                clef_probs={"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
                classifier_cost_usd=0.0002,
                clef_latency_ms=1.0,
                local_latency_ms=0.5,
                cache_suppressed_downgrade=False,
                cache_break=False,
                expected_cost_usd=0.01,
                selected_expected_loss=0.02,
                fallback_triggered=False,
            )

    fb_route = _FbRouteClient()
    with MultiProtocolLLMClient(
        cfg,
        pricing_path=_REAL_PRICING_JSON,
        transport=httpx.MockTransport(_fb_handler),
    ) as client2:
        rep = run_four_baseline_replay(
            [task],
            cfg,
            sidecar_url="http://mock",
            repeats=1,
            llm_client=client2,
            route_client=fb_route,
            arms=["adaptive_router"],
        )
    assert rep.attempts_log[0].passed is True
    assert rep.attempts_log[0].models_used == ["deepseek-flash|null", "claude-opus-5-5|max"]
    assert fb_route.seen_timeouts and all(t is not None and t > 0.0 for t in fb_route.seen_timeouts)

    # 3. Duplicate task_id in run_four_baseline_replay must raise ValueError
    with pytest.raises(ValueError, match="Duplicate task_id"):
        run_four_baseline_replay(
            [task, task],
            cfg,
            sidecar_url="http://mock",
            repeats=1,
            llm_client=_BriefMockLLM(),
            arms=["all_flash"],
        )


def test_replay_tasks_all_fail_baseline_before_edits(tmp_path: Path) -> None:
    tasks = load_replay_tasks(_REAL_TASKS_JSONL)
    assert len(tasks) == 24
    for task in tasks:
        sandbox_dir = tmp_path / task.task_id
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        _populate_sandbox(sandbox_dir, task.setup_files)
        timed_out, rc, _out, _err = _run_subprocess_with_pg_kill(
            task.verify_cmd, cwd=sandbox_dir, timeout_sec=5.0
        )
        assert not timed_out, f"Task {task.task_id} baseline verify_cmd timed out unexpectedly"
        assert rc != 0, f"Task {task.task_id} passed verify_cmd on untouched setup_files!"
