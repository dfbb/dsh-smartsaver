from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.tree import DecisionTreeClassifier

from control_plane.api.app import create_app
from control_plane.api.schemas import (
    RouteRequest,
    TelemetryRequest,
    build_control_plane_v1_schema,
)
from control_plane.config_loader.loader import LoadedConfig, load_config
from control_plane.jev_client.client import (
    DecisionResult,
    MalformedDecisionError,
    QuestionSpec,
)
from control_plane.jev_client.questions import compute_questions_sha256
from control_plane.policy_engine.engine import compute_bundle_sha256
from control_plane.rollout.bucketer import assign_bucket
from control_plane.storage.db import ActiveRolloutState, SQLiteStore

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REAL_V1_BUNDLE = _REPO_ROOT / "data" / "registry" / "v1"
_REAL_PRICING = _REPO_ROOT / "data" / "pricing_table.json"
_COMMITTED_SCHEMA = _REPO_ROOT / "data" / "schemas" / "control_plane_v1.schema.json"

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


class SpyJevClient:
    """Deterministic zero-latency Jev/Clef spy for FastAPI control-plane tests."""

    def __init__(self, *, cost_per_call_usd: float = 0.0002) -> None:
        self.call_count = 0
        self.calls: list[dict[str, Any]] = []
        self.fail_malformed = False
        self.fail_timeout = False
        self.critical_unclear = False
        self.inject_nan = False
        self.cost_per_call_usd = cost_per_call_usd
        self.redact_enabled = True

    async def classify_once(
        self,
        packet_text: str,
        questions: list[QuestionSpec],
        *,
        allow_candidate_batch: bool = False,
    ) -> DecisionResult:
        self.call_count += 1
        self.calls.append(
            {
                "packet_text": packet_text,
                "question_ids": [q.id for q in questions],
                "allow_candidate_batch": allow_candidate_batch,
            }
        )
        if self.fail_timeout:
            raise TimeoutError("Clef request timed out after 1200ms")
        if self.fail_malformed:
            raise MalformedDecisionError("Truncated JSON from Clef")

        probs: dict[str, dict[str, float]] = {}
        for idx, q in enumerate(questions):
            if self.inject_nan and idx == 0:
                probs[q.id] = {"yes": float("nan"), "no": 0.5, "unclear": 0.5}
            elif self.critical_unclear and idx == 0:
                probs[q.id] = {"yes": 0.15, "no": 0.15, "unclear": 0.70}
            elif idx == 0:
                probs[q.id] = {"yes": 0.05, "no": 0.90, "unclear": 0.05}
            else:
                probs[q.id] = {"yes": 0.10, "no": 0.85, "unclear": 0.05}

        return DecisionResult(
            probabilities=probs,
            latency_ms=0.0,
            classifier_cost_usd=self.cost_per_call_usd,
            raw_question_count=len(questions),
        )


def _load_test_config(tmp_path: Path) -> LoadedConfig:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_SAMPLE_CONFIG_YAML, encoding="utf-8")
    return load_config(
        cfg_path,
        env={
            "DEEPSEEK_TOKEN": "ds-test-token",
            "CLAUDE_TOKEN": "cl-test-token",
            "GPT_TOKEN": "gp-test-token",
            "CLOUDFLARE_TOKEN": "cf-test-token",
            "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
        },
    )


def _build_synthetic_bundle(
    bundle_dir: Path,
    *,
    policy_version: str = "v1",
    n_questions: int = 9,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    questions = [
        QuestionSpec(
            id=f"q{i + 1}",
            prompt=f"Synthetic capability question {i + 1}?",
            options=["yes", "no", "unclear"],
        )
        for i in range(n_questions)
    ]
    q_sha = compute_questions_sha256(questions)
    questions_doc = {
        "schema_version": "1.0",
        "questions": [q.model_dump() for q in questions],
        "questions_sha256": q_sha,
    }
    (bundle_dir / "questions.json").write_text(
        json.dumps(questions_doc, indent=2), encoding="utf-8"
    )

    rng = np.random.default_rng(42)
    n_features = n_questions * 3
    X = rng.uniform(0.0, 0.3, size=(24, n_features))
    X[:12, 0] = 0.85
    X[12:, 1] = 0.85
    y = np.array([1] * 12 + [0] * 12, dtype=int)
    tree = DecisionTreeClassifier(max_depth=1, random_state=42)
    tree.fit(X, y)

    leaf_ids = tree.apply(X)
    leaf_posteriors: dict[int, np.ndarray] = {}
    for lid in np.unique(leaf_ids):
        mask = leaf_ids == lid
        hard_frac = float(np.mean(y[mask]))
        if hard_frac > 0.5:
            leaf_posteriors[int(lid)] = np.array([0.95, 0.25, 0.70], dtype=np.float64)
        else:
            leaf_posteriors[int(lid)] = np.array([0.95, 0.96, 0.94], dtype=np.float64)

    model_payload = {
        "family": "sparse_tree_1_2",
        "estimator": tree,
        "leaf_posteriors": leaf_posteriors,
        "priors": np.array([0.95, 0.65, 0.85], dtype=np.float64),
    }
    model_path = bundle_dir / "model.joblib"
    joblib.dump(model_payload, model_path, compress=0)
    model_bytes = model_path.read_bytes()

    pricing = {
        "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
        "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0, "cache_write": 6.25},
        "claude-fable-5-2": {"in": 10.0, "cached_in": 0.2, "out": 40.0, "cache_write": 12.5},
        "claude-sonnet-5-5": {"in": 2.4, "cached_in": 0.2, "out": 10.0, "cache_write": 3.0},
        "gpt-6.2-astra": {"in": 8.0, "cached_in": 0.4, "out": 40.0, "cache_write": 8.0},
        "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0},
    }
    policy_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "active_actions": [
            "claude-opus-5-5|max",
            "deepseek-flash|null",
            "gpt-6.2-sol|null",
        ],
        "critical_question_ids": ["q1"],
        "proxy_penalties": {
            "claude-opus-5-5|max": 0.0,
            "deepseek-flash|null": 0.0,
            "gpt-6.2-sol|null": 0.005,
        },
        "alias_table": {"gpt-6.1-sol": "gpt-6.2-sol|null"},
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
    bundle_sha = compute_bundle_sha256(policy_payload, q_sha, model_bytes)
    policy_payload["bundle_sha256"] = bundle_sha
    (bundle_dir / "routing_policy.json").write_text(
        json.dumps(policy_payload, indent=2), encoding="utf-8"
    )
    manifest_payload = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "bundle_sha256": bundle_sha,
        "questions_sha256": q_sha,
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )
    return bundle_dir


def _make_test_app(
    tmp_path: Path,
    *,
    max_packet_tokens: int = 4000,
    versions: tuple[str, ...] = ("v1",),
) -> tuple[Any, SpyJevClient, Path, Path]:
    cfg = _load_test_config(tmp_path)
    registry_dir = tmp_path / "registry"
    for ver in versions:
        _build_synthetic_bundle(registry_dir / ver, policy_version=ver, n_questions=9)
    db_path = tmp_path / "control_plane.sqlite"
    spy_clef = SpyJevClient()
    app = create_app(
        cfg,
        registry_dir,
        db_path,
        jev_client=spy_clef,  # type: ignore[arg-type]
        max_packet_tokens=max_packet_tokens,
    )
    return app, spy_clef, db_path, registry_dir


@contextlib.asynccontextmanager
async def _asgi_client(app: Any) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:18790"
        ) as client:
            yield client


def _base_route_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "session_id": "sess-001",
        "request_text": "Write a unit test for add(a, b).",
        "last_two_visible_messages": [
            {"role": "user", "visible": True, "text": "Open math_utils.py"},
            {"role": "assistant", "visible": True, "text": "Opened math_utils.py"},
        ],
        "loaded_skill_prefix": "python-testing-skill",
        "has_attachment": False,
        "prefix_tokens": 500,
        "expected_new_input_tokens": 120,
    }
    payload.update(overrides)
    return payload


def _base_telemetry_payload(trace_id: str, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trace_id": trace_id,
        "session_id": "sess-001",
        "policy_version": "v1",
        "bucket": "stable",
        "route_source": "sidecar_routed",
        "selected_model": "deepseek-flash",
        "thinking": None,
        "misroute_suspected": False,
        "fallback_triggered": False,
        "execution_cost_usd": 0.002,
        "classifier_cost_usd": 0.0002,
        "cache_hit_ratio": 0.85,
        "cache_break_count": 0,
        "cache_break_wasted_usd": 0.0,
        "e2e_latency_ms": 420.0,
    }
    payload.update(overrides)
    return payload


@pytest.mark.asyncio
async def test_route_fail_closed_on_attachment_or_clipped_packet_without_calling_clef(
    tmp_path: Path,
) -> None:
    app, spy_clef, db_path, _ = _make_test_app(tmp_path, max_packet_tokens=4000)
    async with _asgi_client(app) as client:
        r1 = await client.post("/v1/route", json=_base_route_payload(has_attachment=True))
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["selected_model"] == "claude-opus-5-5"
        assert d1["thinking"] == "max"
        assert d1["decision_reason"] == "fail_closed_attachment"
        assert d1["clef_called"] is False
        assert d1["fallback_triggered"] is False
        assert spy_clef.call_count == 0

        r2 = await client.post(
            "/v1/route", json=_base_route_payload(request_text="word " * 5000)
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["selected_model"] == "claude-opus-5-5"
        assert d2["thinking"] == "max"
        assert d2["decision_reason"] == "fail_closed_clipped_packet"
        assert d2["clef_called"] is False
        assert spy_clef.call_count == 0

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT decision_reason, clef_called FROM routing_decisions ORDER BY created_at"
        ).fetchall()
        assert rows == [
            ("fail_closed_attachment", 0),
            ("fail_closed_clipped_packet", 0),
        ]
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_route_strips_forbidden_fields_and_keeps_only_last_two_visible_messages(
    tmp_path: Path,
) -> None:
    app, spy_clef, _, _ = _make_test_app(tmp_path)
    payload = _base_route_payload(
        tool_output="SECRET_TOP_TOOL_OUTPUT",
        hidden_messages=["SECRET_HIDDEN_MSG"],
        reasoning="SECRET_TOP_REASONING",
        private_reasoning="SECRET_PRIVATE_REASONING",
        attachments=[{"name": "secret.png"}],
        last_two_visible_messages=[
            {"role": "user", "visible": True, "text": "older-visible-msg-0"},
            {"role": "tool", "visible": True, "text": "SECRET_ROLE_TOOL_MSG"},
            {"role": "assistant", "visible": False, "text": "SECRET_HIDDEN_FLAG_MSG"},
            {
                "role": "user",
                "visible": True,
                "text": "visible-msg-1",
                "private_reasoning": "SECRET_NESTED_REASONING",
                "tool_output": "SECRET_NESTED_TOOL_OUT",
            },
            {
                "role": "assistant",
                "visible": True,
                "text": "visible-msg-2",
                "reasoning": "SECRET_NESTED_R2",
            },
        ],
    )
    async with _asgi_client(app) as client:
        resp = await client.post("/v1/route", json=payload)
        assert resp.status_code == 200
        assert spy_clef.call_count == 1
        sent_packet = spy_clef.calls[0]["packet_text"]

    for forbidden in (
        "SECRET_TOP_TOOL_OUTPUT",
        "SECRET_HIDDEN_MSG",
        "SECRET_TOP_REASONING",
        "SECRET_PRIVATE_REASONING",
        "secret.png",
        "SECRET_ROLE_TOOL_MSG",
        "SECRET_HIDDEN_FLAG_MSG",
        "SECRET_NESTED_REASONING",
        "SECRET_NESTED_TOOL_OUT",
        "SECRET_NESTED_R2",
        "older-visible-msg-0",
    ):
        assert forbidden not in sent_packet

    assert "visible-msg-1" in sent_packet
    assert "visible-msg-2" in sent_packet
    assert "python-testing-skill" in sent_packet
    assert "Write a unit test for add(a, b)." in sent_packet


@pytest.mark.asyncio
async def test_route_calls_clef_once_persists_all_questions_and_handles_malformed_and_unclear_fail_closed(
    tmp_path: Path,
) -> None:
    app, spy_clef, db_path, _ = _make_test_app(tmp_path)
    async with _asgi_client(app) as client:
        ok = await client.post("/v1/route", json=_base_route_payload())
        assert ok.status_code == 200
        ok_data = ok.json()
        assert spy_clef.call_count == 1
        assert ok_data["clef_called"] is True
        assert len(ok_data["clef_probs"]) == 9
        assert ok_data["selected_model"] == "deepseek-flash"
        assert ok_data["thinking"] is None

        tel = await client.post(
            "/v1/telemetry",
            json=_base_telemetry_payload(
                ok_data["trace_id"],
                route_source="sidecar_routed",
                cache_hit_ratio=0.82,
            ),
        )
        assert tel.status_code == 202

        for idx, source in enumerate(
            ("plugin_fail_closed", "sidecar_fallback", "manual_override"), start=1
        ):
            orphan = await client.post(
                "/v1/telemetry",
                json=_base_telemetry_payload(
                    f"plugin-local-uuid-{idx}",
                    route_source=source,
                    selected_model="claude-opus-5-5",
                    thinking="max",
                    fallback_triggered=(source == "sidecar_fallback"),
                    cache_hit_ratio=0.90,
                ),
            )
            assert orphan.status_code == 202

        bad_tel = await client.post(
            "/v1/telemetry",
            json=_base_telemetry_payload("bad-src-1", route_source="unknown_source"),
        )
        assert bad_tel.status_code == 422

        spy_clef.critical_unclear = True
        unclear_resp = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-unclear")
        )
        assert unclear_resp.status_code == 200
        assert (
            unclear_resp.json()["selected_model"],
            unclear_resp.json()["thinking"],
        ) == ("claude-opus-5-5", "max")
        assert unclear_resp.json()["decision_reason"] == "fail_closed_unclear"
        assert spy_clef.call_count == 2
        spy_clef.critical_unclear = False

        spy_clef.fail_malformed = True
        fb = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-malformed")
        )
        assert fb.status_code == 200
        fb_data = fb.json()
        assert (fb_data["selected_model"], fb_data["thinking"]) == (
            "claude-opus-5-5",
            "max",
        )
        assert fb_data["decision_reason"] == "fail_closed_classifier_error"
        assert fb_data["clef_called"] is True
        assert fb_data["fallback_triggered"] is True
        assert spy_clef.call_count == 3

        spy_clef.fail_malformed = False
        spy_clef.fail_timeout = True
        to_resp = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-timeout")
        )
        assert to_resp.status_code == 200
        assert to_resp.json()["decision_reason"] == "fail_closed_classifier_error"
        assert to_resp.json()["fallback_triggered"] is True
        assert spy_clef.call_count == 4

        spy_clef.fail_timeout = False
        spy_clef.inject_nan = True
        nan_resp = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-nan")
        )
        assert nan_resp.status_code == 200
        nd = nan_resp.json()
        assert (nd["selected_model"], nd["thinking"]) == ("claude-opus-5-5", "max")
        assert nd["decision_reason"] == "fail_closed_invalid_probs"
        assert nd["clef_probs"] == {}
        assert spy_clef.call_count == 5
        spy_clef.inject_nan = False

    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        stored_probs_raw = conn.execute(
            "SELECT clef_probs_json FROM routing_decisions WHERE trace_id = ?",
            (ok_data["trace_id"],),
        ).fetchone()[0]
        stored_probs = json.loads(stored_probs_raw)
        assert len(stored_probs) == 9

        tel_sources = [
            r[0]
            for r in conn.execute(
                "SELECT route_source FROM telemetry_events ORDER BY id"
            ).fetchall()
        ]
        assert tel_sources == [
            "sidecar_routed",
            "plugin_fail_closed",
            "sidecar_fallback",
            "manual_override",
        ]
    finally:
        conn.close()


def test_sticky_session_bucketing_survives_rollout_expansion_and_blocked_canary_fallback(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "bucketing.sqlite")
    try:
        now = time.time()
        store.set_active_state(
            ActiveRolloutState(
                rollout_id="r-v2",
                stable_version="v1",
                canary_version="v2",
                canary_ratio=0.20,
                stage="canary_20",
                stage_started_at=now,
                updated_at=now,
            )
        )

        initial: dict[str, tuple[str, str]] = {}
        for i in range(60):
            sid = f"session-{i:03d}"
            initial[sid] = assign_bucket(store, sid, "r-v2", "v1", "v2", 0.20)

        canary_sids = [s for s, (b, _) in initial.items() if b == "canary"]
        stable_sids = [s for s, (b, _) in initial.items() if b == "stable"]
        assert len(canary_sids) >= 3
        assert len(stable_sids) >= 20

        # Expand rollout 20% -> 50%: existing sessions MUST stay sticky in their bound bucket/version.
        for sid, expected in initial.items():
            assert assign_bucket(store, sid, "r-v2", "v1", "v2", 0.50) == expected

        new_buckets = [
            assign_bucket(store, f"new-session-{i:03d}", "r-v2", "v1", "v2", 0.50)[0]
            for i in range(40)
        ]
        assert "canary" in new_buckets and "stable" in new_buckets

        store.block_version("v2", "sha-v2", reason="circuit_breaker_cache_drop")
        for sid in canary_sids:
            assert assign_bucket(store, sid, "r-v2", "v1", "v2", 0.50) == (
                "stable",
                "v1",
            )
        assert assign_bucket(store, canary_sids[0], "r-v2", "v1", None, 0.0) == (
            "stable",
            "v1",
        )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_route_candidate_models_subset_filtering_and_empty_intersection(
    tmp_path: Path,
) -> None:
    app, _, _, _ = _make_test_app(tmp_path)
    async with _asgi_client(app) as client:
        r_subset = await client.post(
            "/v1/route",
            json=_base_route_payload(
                session_id="sess-subset",
                candidate_models=["gpt-6.2-sol", "claude-opus-5-5"],
            ),
        )
        assert r_subset.status_code == 200
        assert r_subset.json()["selected_model"] in {"gpt-6.2-sol", "claude-opus-5-5"}
        assert r_subset.json()["decision_reason"] == "min_expected_loss"

        r_alias = await client.post(
            "/v1/route",
            json=_base_route_payload(
                session_id="sess-alias",
                candidate_models=["gpt-6.1-sol"],
            ),
        )
        assert r_alias.status_code == 200
        assert r_alias.json()["selected_model"] == "gpt-6.2-sol"

        r_empty = await client.post(
            "/v1/route",
            json=_base_route_payload(
                session_id="sess-empty",
                candidate_models=["claude-fable-5-2", "nonexistent-model"],
            ),
        )
        assert r_empty.status_code == 200
        assert (
            r_empty.json()["selected_model"],
            r_empty.json()["thinking"],
        ) == ("claude-opus-5-5", "max")
        assert r_empty.json()["decision_reason"] == "fail_closed_no_candidates"


@pytest.mark.asyncio
async def test_health_status_and_control_plane_schema_sync(tmp_path: Path) -> None:
    app, _, _, _ = _make_test_app(tmp_path, versions=("v1", "v2"))
    async with _asgi_client(app) as client:
        h = await client.get("/v1/health")
        assert h.status_code == 200
        hd = h.json()
        assert hd["status"] == "ok"
        assert hd["sqlite_journal_mode"].lower() == "wal"
        assert set(hd["loaded_versions"]) == {"v1", "v2"}

        await client.post("/v1/route", json=_base_route_payload())
        st = await client.get("/v1/status")
        assert st.status_code == 200
        sd = st.json()
        assert sd["rollout"]["stable_version"] == "v1"
        assert sd["counts"]["routing_decisions"] == 1
        assert sd["execution_action_count"] == 9

    assert _COMMITTED_SCHEMA.is_file(), (
        f"Missing committed schema file at {_COMMITTED_SCHEMA}"
    )
    committed = json.loads(_COMMITTED_SCHEMA.read_text(encoding="utf-8"))
    generated = build_control_plane_v1_schema()
    assert committed == generated

    for model_name, model_schema in committed.get("$defs", {}).items():
        for prop_name in model_schema.get("properties", {}):
            assert prop_name == prop_name.lower(), (
                f"Property {model_name}.{prop_name} is not snake_case"
            )


@pytest.mark.asyncio
async def test_local_latency_p95_under_30ms_and_real_v1_bundle_smoke(
    tmp_path: Path,
) -> None:
    app, spy_clef, _, _ = _make_test_app(tmp_path)
    wall_latencies_ms: list[float] = []
    reported_local_ms: list[float] = []
    async with _asgi_client(app) as client:
        for i in range(3):
            resp = await client.post(
                "/v1/route", json=_base_route_payload(session_id=f"warm-{i}")
            )
            assert resp.status_code == 200
        for i in range(60):
            t0 = time.perf_counter()
            resp = await client.post(
                "/v1/route", json=_base_route_payload(session_id=f"perf-{i % 10}")
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200
            wall_latencies_ms.append(elapsed_ms)
            reported_local_ms.append(resp.json()["local_latency_ms"])

    assert spy_clef.call_count == 63
    p95_wall = float(np.percentile(wall_latencies_ms, 95))
    p95_local = float(np.percentile(reported_local_ms, 95))
    assert p95_local <= 30.0, f"local_latency_ms P95={p95_local:.3f}ms > 30ms"
    assert p95_wall <= 30.0, f"ASGI wall P95={p95_wall:.3f}ms > 30ms"

    if _REAL_V1_BUNDLE.is_dir():
        cfg = _load_test_config(tmp_path)
        spy_real = SpyJevClient()
        real_app = create_app(
            cfg,
            _REAL_V1_BUNDLE.parent,
            tmp_path / "real_v1.sqlite",
            jev_client=spy_real,  # type: ignore[arg-type]
            pricing_path=_REAL_PRICING if _REAL_PRICING.is_file() else None,
        )
        async with _asgi_client(real_app) as client:
            r = await client.post(
                "/v1/route", json=_base_route_payload(session_id="real-s1")
            )
            assert r.status_code == 200
            data = r.json()
            assert data["policy_version"] == "v1"
            assert len(data["clef_probs"]) == 6
            assert data["local_latency_ms"] <= 30.0
            tel = await client.post(
                "/v1/telemetry",
                json=_base_telemetry_payload(
                    data["trace_id"],
                    selected_model=data["selected_model"],
                    thinking=data["thinking"],
                ),
            )
            assert tel.status_code == 202


@pytest.mark.asyncio
async def test_route_warm_cache_downgrade_suppression_and_combined_packet_clipping(
    tmp_path: Path,
) -> None:
    app, spy_clef, db_path, _ = _make_test_app(tmp_path, max_packet_tokens=4000)
    async with _asgi_client(app) as client:
        # Warm sticky cache > 16K tokens on claude-opus-5-5|max suppresses downgrade to deepseek-flash.
        warm_resp = await client.post(
            "/v1/route",
            json=_base_route_payload(
                session_id="sess-warm-hold",
                cache_sticky_model="claude-opus-5-5",
                cache_sticky_thinking="max",
                prefix_tokens=20000,
                expected_new_input_tokens=150,
                seconds_since_last_turn=12.0,
                cache_ttl_sec=300.0,
            ),
        )
        assert warm_resp.status_code == 200
        wd = warm_resp.json()
        assert wd["selected_model"] == "claude-opus-5-5"
        assert wd["thinking"] == "max"
        assert wd["cache_suppressed_downgrade"] is True
        assert wd["cache_break"] is False
        assert wd["decision_reason"] == "warm_cache_downgrade_suppressed"
        assert spy_clef.call_count == 1

        # Combined skill prefix + messages exceeding max_packet_tokens clips before calling Clef.
        clipped = await client.post(
            "/v1/route",
            json=_base_route_payload(
                session_id="sess-combined-clip",
                loaded_skill_prefix="skill " * 2500,
                request_text="task " * 2000,
            ),
        )
        assert clipped.status_code == 200
        assert clipped.json()["decision_reason"] == "fail_closed_clipped_packet"
        assert spy_clef.call_count == 1

    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT cache_suppressed_downgrade, cache_break FROM routing_decisions WHERE trace_id = ?",
            (wd["trace_id"],),
        ).fetchone()
        assert row == (1, 0)
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_http_canary_routing_blocked_fallback_and_telemetry_signal_inference(
    tmp_path: Path,
) -> None:
    app, _, db_path, _ = _make_test_app(tmp_path, versions=("v1", "v2"))
    store: SQLiteStore = app.state.store
    now = time.time()
    store.set_active_state(
        ActiveRolloutState(
            rollout_id="rollout-v2-test",
            stable_version="v1",
            canary_version="v2",
            canary_ratio=1.0,
            stage="canary_50",
            stage_started_at=now,
            updated_at=now,
        )
    )

    async with _asgi_client(app) as client:
        r_canary = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-canary-http")
        )
        assert r_canary.status_code == 200
        cd = r_canary.json()
        assert cd["bucket"] == "canary"
        assert cd["policy_version"] == "v2"

        # Block v2 -> same session falls back safely to stable v1 and /v1/status lists blocked v2.
        store.block_version("v2", "sha-v2-bad", reason="misroute_spike")
        r_fallback = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-canary-http")
        )
        assert r_fallback.status_code == 200
        fd = r_fallback.json()
        assert fd["bucket"] == "stable"
        assert fd["policy_version"] == "v1"

        status = await client.get("/v1/status")
        assert status.status_code == 200
        blocked = status.json()["blocked_versions"]
        assert len(blocked) == 1
        assert blocked[0]["version"] == "v2"
        assert blocked[0]["reason"] == "misroute_spike"

        tel = await client.post(
            "/v1/telemetry",
            json=_base_telemetry_payload(
                cd["trace_id"],
                escalated=True,
                retry_count=2,
                extra={"custom_tag": "unit-test"},
            ),
        )
        assert tel.status_code == 202

    conn = sqlite3.connect(db_path)
    try:
        trow = conn.execute(
            "SELECT misroute_suspected, extra_json FROM telemetry_events WHERE trace_id = ?",
            (cd["trace_id"],),
        ).fetchone()
        assert trow[0] == 1
        extra = json.loads(trow[1])
        assert extra["escalated"] is True
        assert extra["retry_count"] == 2
        assert extra["custom_tag"] == "unit-test"
    finally:
        conn.close()


def test_main_cli_binds_localhost_and_respects_port_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from control_plane.api import app as app_module

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_SAMPLE_CONFIG_YAML, encoding="utf-8")
    registry_dir = tmp_path / "registry"
    _build_synthetic_bundle(registry_dir / "v1", policy_version="v1", n_questions=9)
    db_path = tmp_path / "cli.sqlite"

    monkeypatch.setenv("DEEPSEEK_TOKEN", "ds")
    monkeypatch.setenv("CLAUDE_TOKEN", "cl")
    monkeypatch.setenv("GPT_TOKEN", "gp")
    monkeypatch.setenv("CLOUDFLARE_TOKEN", "cf")
    monkeypatch.setenv("CLOUDFLARE_AI_URL", "https://cf.example/ai/run/")
    monkeypatch.setenv("DSH_SMARTSAVER_PORT", "19790")

    captured: dict[str, Any] = {}

    def _fake_run(app_obj: Any, *, host: str, port: int, log_level: str) -> None:
        captured["app"] = app_obj
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level
        app_obj.state.store.close()

    monkeypatch.setattr(app_module.uvicorn, "run", _fake_run)
    app_module.main(
        [
            "--config",
            str(cfg_path),
            "--registry",
            str(registry_dir),
            "--db",
            str(db_path),
        ]
    )
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 19790
    assert captured["log_level"] == "info"

    # Empty env var strings fall back cleanly to defaults instead of raising ValueError.
    monkeypatch.setenv("DSH_SMARTSAVER_PORT", "")
    monkeypatch.setenv("DSH_SMARTSAVER_MAX_PACKET_TOKENS", "")
    captured.clear()
    app_module.main(
        [
            "--config",
            str(cfg_path),
            "--registry",
            str(registry_dir),
            "--db",
            str(db_path),
        ]
    )
    assert captured["port"] == 18790


def test_sqlite_store_nested_transaction_rolls_back_inner_writes(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "nested_tx.sqlite")
    try:
        # Outer transaction fails after inner set_active_state -> zero partial commit!
        with pytest.raises(RuntimeError, match="outer failure"):
            with store.transaction():
                store.set_active_state(rollout_id="r-rollback", stable_version="v1")
                store.save_session_assignment("r-rollback", "s1", "stable", "v1")
                raise RuntimeError("outer failure")

        assert store.get_active_state() is None
        assert store.get_session_assignment("r-rollback", "s1") is None

        # Caught inner savepoint failure keeps outer writes intact while rolling back inner writes.
        with store.transaction():
            store.set_active_state(rollout_id="r-keep", stable_version="v1")
            try:
                with store.transaction():
                    store.save_session_assignment("r-keep", "s-drop", "stable", "v1")
                    raise RuntimeError("inner failure")
            except RuntimeError:
                pass

        kept = store.get_active_state()
        assert kept is not None
        assert kept.rollout_id == "r-keep"
        assert store.get_session_assignment("r-keep", "s-drop") is None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_hot_load_corrupt_or_sha_blocked_canary_falls_back_with_accurate_attribution(
    tmp_path: Path,
) -> None:
    # Start app with only v1 preloaded; v2 bundles are hot-loaded at request time.
    app, _, db_path, registry_dir = _make_test_app(tmp_path, versions=("v1",))
    store: SQLiteStore = app.state.store
    now = time.time()

    async with _asgi_client(app) as client:
        # 1. Corrupt canary bundle (tampered JSON / checksum mismatch) falls back to stable v1 without HTTP 500.
        corrupt_dir = _build_synthetic_bundle(
            registry_dir / "v2_corrupt", policy_version="v2_corrupt", n_questions=9
        )
        (corrupt_dir / "routing_policy.json").write_text("{bad json", encoding="utf-8")
        store.set_active_state(
            ActiveRolloutState(
                rollout_id="r-corrupt",
                stable_version="v1",
                canary_version="v2_corrupt",
                canary_ratio=1.0,
                stage="canary_100",
                stage_started_at=now,
                updated_at=now,
            )
        )
        r_corrupt = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-hot-corrupt")
        )
        assert r_corrupt.status_code == 200
        d_corrupt = r_corrupt.json()
        assert d_corrupt["policy_version"] == "v1"
        assert d_corrupt["bucket"] == "stable"
        assert "v2_corrupt" not in app.state.engines

        # 2. Version mismatch between directory and manifest falls back safely to stable v1.
        mismatch_dir = _build_synthetic_bundle(
            registry_dir / "v2_mismatch", policy_version="v999", n_questions=9
        )
        assert mismatch_dir.is_dir()
        store.set_active_state(
            ActiveRolloutState(
                rollout_id="r-mismatch",
                stable_version="v1",
                canary_version="v2_mismatch",
                canary_ratio=1.0,
                stage="canary_100",
                stage_started_at=now,
                updated_at=now,
            )
        )
        r_mismatch = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-hot-mismatch")
        )
        assert r_mismatch.status_code == 200
        assert r_mismatch.json()["policy_version"] == "v1"
        assert r_mismatch.json()["bucket"] == "stable"
        assert "v2_mismatch" not in app.state.engines
        assert "v999" not in app.state.engines

        # 3. Valid canary bundle whose bundle_sha256 is blocked under another version name falls back to stable v1.
        sha_blocked_dir = _build_synthetic_bundle(
            registry_dir / "v2_shablocked", policy_version="v2_shablocked", n_questions=9
        )
        blocked_sha = json.loads(
            (sha_blocked_dir / "manifest.json").read_text(encoding="utf-8")
        )["bundle_sha256"]
        store.block_version("v2_recalled_alias", blocked_sha, reason="bad_bundle_sha")
        store.set_active_state(
            ActiveRolloutState(
                rollout_id="r-shablocked",
                stable_version="v1",
                canary_version="v2_shablocked",
                canary_ratio=1.0,
                stage="canary_100",
                stage_started_at=now,
                updated_at=now,
            )
        )
        r_sha = await client.post(
            "/v1/route", json=_base_route_payload(session_id="sess-hot-shablocked")
        )
        assert r_sha.status_code == 200
        d_sha = r_sha.json()
        assert d_sha["policy_version"] == "v1"
        assert d_sha["bucket"] == "stable"
        assert "v2_shablocked" not in app.state.engines

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT trace_id, policy_version, bucket FROM routing_decisions"
        ).fetchall()
        by_trace = {r[0]: (r[1], r[2]) for r in rows}
        assert by_trace[d_corrupt["trace_id"]] == ("v1", "stable")
        assert by_trace[r_mismatch.json()["trace_id"]] == ("v1", "stable")
        assert by_trace[d_sha["trace_id"]] == ("v1", "stable")
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_sticky_model_without_timestamp_defaults_to_cold_and_seam_polish(
    tmp_path: Path,
) -> None:
    app, spy_clef, _, _ = _make_test_app(tmp_path)
    async with _asgi_client(app) as client:
        # Sticky model without seconds_since_last_turn or last_turn_timestamp MUST be treated as cold.
        resp = await client.post(
            "/v1/route",
            json=_base_route_payload(
                session_id="sess-sticky-no-ts",
                cache_sticky_model="claude-opus-5-5",
                cache_sticky_thinking="max",
                prefix_tokens=20000,
                expected_new_input_tokens=150,
                cache_ttl_sec=300.0,
                last_two_visible_messages=[
                    {"role": "user", "visible": True, "text": "   ", "content": "fallback content text"},
                ],
            ),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["cache_suppressed_downgrade"] is False
        assert data["cache_break"] is False
        assert data["selected_model"] == "deepseek-flash"
        assert "fallback content text" in spy_clef.calls[-1]["packet_text"]

    # Blank canary_version normalizes cleanly to None in bucketer.
    store = SQLiteStore(tmp_path / "blank_canary.sqlite")
    try:
        assert assign_bucket(store, "sess-1", "r1", "v1", "   ", 1.0) == ("stable", "v1")
    finally:
        store.close()

    # Non-finite floats rejected by schemas.
    with pytest.raises(ValidationError):
        RouteRequest(session_id="s1", seconds_since_last_turn=float("nan"))
    with pytest.raises(ValidationError):
        TelemetryRequest(
            trace_id="t1",
            session_id="s1",
            route_source="sidecar_routed",
            selected_model="deepseek-flash",
            execution_cost_usd=float("inf"),
        )


def test_main_cli_thinking_switch_breaks_cache_env_override_and_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from control_plane.api import app as app_module

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_SAMPLE_CONFIG_YAML, encoding="utf-8")
    registry_dir = tmp_path / "registry"
    bundle_dir = _build_synthetic_bundle(registry_dir / "v1", policy_version="v1", n_questions=9)
    policy_doc = json.loads((bundle_dir / "routing_policy.json").read_text(encoding="utf-8"))
    policy_doc["cache_control_config"]["thinking_switch_breaks_cache"] = True
    q_sha = policy_doc["questions_sha256"]
    model_bytes = (bundle_dir / "model.joblib").read_bytes()
    new_sha = compute_bundle_sha256(policy_doc, q_sha, model_bytes)
    policy_doc["bundle_sha256"] = new_sha
    (bundle_dir / "routing_policy.json").write_text(json.dumps(policy_doc), encoding="utf-8")
    mf_doc = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    mf_doc["bundle_sha256"] = new_sha
    (bundle_dir / "manifest.json").write_text(json.dumps(mf_doc), encoding="utf-8")

    db_path = tmp_path / "cli_cache_cfg.sqlite"
    monkeypatch.setenv("DEEPSEEK_TOKEN", "ds")
    monkeypatch.setenv("CLAUDE_TOKEN", "cl")
    monkeypatch.setenv("GPT_TOKEN", "gp")
    monkeypatch.setenv("CLOUDFLARE_TOKEN", "cf")
    monkeypatch.setenv("CLOUDFLARE_AI_URL", "https://cf.example/ai/run/")

    observed: list[bool] = []

    def _fake_run(app_obj: Any, *, host: str, port: int, log_level: str) -> None:
        observed.append(app_obj.state.engines["v1"].cache_cfg.thinking_switch_breaks_cache)
        app_obj.state.store.close()

    monkeypatch.setattr(app_module.uvicorn, "run", _fake_run)

    for raw_env, expected in [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("1", True),
        ("true", True),
    ]:
        if raw_env is None:
            monkeypatch.delenv("DSH_SMARTSAVER_THINKING_SWITCH_BREAKS_CACHE", raising=False)
        else:
            monkeypatch.setenv("DSH_SMARTSAVER_THINKING_SWITCH_BREAKS_CACHE", raw_env)
        app_module.main(
            [
                "--config",
                str(cfg_path),
                "--registry",
                str(registry_dir),
                "--db",
                str(db_path),
            ]
        )
        assert observed[-1] is expected

