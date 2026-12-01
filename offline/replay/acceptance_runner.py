"""End-to-end v1.0 acceptance drill: auto-evolution, fault-injection rollback, holdout eval & replay."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import httpx
import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.tree import DecisionTreeClassifier

from control_plane.api.app import create_app
from control_plane.api.schemas import RouteRequest, RouteResponse
from control_plane.config_loader.loader import LoadedConfig, load_config
from control_plane.jev_client.questions import load_frozen_questions
from control_plane.policy_engine.engine import compute_bundle_sha256
from control_plane.rollout.controller import RolloutController, _percentile
from control_plane.storage.db import ActiveRolloutState, SQLiteStore
from offline.evolution.gate import evaluate_evolution_gate, promote_if_passed
from offline.evolution.misroute_miner import mine_misroute_packet
from offline.ingest.pipeline import _load_pricing_table
from offline.policy.baselines import BaselineComparisonReport, evaluate_four_baselines
from offline.replay._dry_run_fixtures import (
    DEFAULT_CONFIG_YAML,
    DryRunJevClient,
    PrefixStatefulMockLLM,
    build_dry_run_fixtures,
    build_mock_simulation_tasks,
)
from offline.replay.harness import (
    ReplayReport,
    ReplayTask,
    _accepts_kwarg,
    load_replay_tasks,
    run_four_baseline_replay,
)

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SHORT_CIRCUIT_REASONS = frozenset({"fail_closed_attachment", "fail_closed_clipped_packet"})

ReplayMode = Literal["live_replay", "simulated_mock", "dry_run_fixture", "custom_client"]


class AcceptanceSummary(BaseModel):
    """Structured v1.0 acceptance verdict across offline, replay, evolution & rollback drills."""

    model_config = ConfigDict(frozen=True)

    replay_mode: ReplayMode
    positive_cycle_promoted: bool
    fault_injection_rolled_back: bool
    blocked_faulty_version: bool
    accuracy_drop_pp: float
    cost_reduction_pct: float
    strict_intersection_accuracy_drop_pp: float
    strict_intersection_cost_reduction_pct: float
    replay_all_repeats_pass_rate: float
    replay_cache_hit_ratio: float
    replay_classifier_cost_usd: float
    replay_median_e2e_latency_ms: float
    all_targets_met: bool
    report_markdown_path: str
    evidence: dict[str, Any]


class _ASGISidecarAdapter:
    """Synchronous route_client bridging run_four_baseline_replay to FastAPI ASGITransport."""

    def __init__(
        self,
        config: LoadedConfig,
        registry_dir: Path,
        db_path: Path,
        pricing_path: Path | None,
        *,
        jev_client: Any = None,
    ) -> None:
        # Keep cache_cfg=None so PolicyEngine.from_bundle loads each bundle's frozen cache_control_config.
        self.app = create_app(
            config=config,
            registry_dir=registry_dir,
            db_path=db_path,
            jev_client=jev_client,
            pricing_path=pricing_path,
            cache_cfg=None,
            auto_evaluate_rollout=False,
        )
        self._stack = ExitStack()
        self._runner: asyncio.Runner | None = None
        self._client: httpx.AsyncClient | None = None

    def __enter__(self) -> _ASGISidecarAdapter:
        self._runner = self._stack.enter_context(asyncio.Runner())
        self._runner.run(self._start_async())
        return self

    async def _start_async(self) -> None:
        self._lifespan_cm = self.app.router.lifespan_context(self.app)
        await self._lifespan_cm.__aenter__()
        self._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://sidecar",
            timeout=10.0,
        )
        await self._client.__aenter__()

    async def _stop_async(self) -> None:
        if self._client is not None:
            await self._client.__aexit__(None, None, None)
        await self._lifespan_cm.__aexit__(None, None, None)

    def __exit__(self, *args: object) -> None:
        try:
            if self._runner is not None:
                self._runner.run(self._stop_async())
        finally:
            self._stack.close()

    def route(self, req: RouteRequest, *, timeout_sec: float | None = None) -> RouteResponse:
        assert self._runner is not None and self._client is not None
        post_kwargs: dict[str, Any] = {"json": req.model_dump(mode="json")}
        if timeout_sec is not None:
            post_kwargs["timeout"] = min(10.0, max(0.05, float(timeout_sec)))
        resp = self._runner.run(self._client.post("/v1/route", **post_kwargs))
        resp.raise_for_status()
        return RouteResponse.model_validate(resp.json())


class _ObservedRouteClient:
    """Transparent proxy capturing real local_latency_ms and Clef/Neon metadata from external route_client."""

    def __init__(self, inner: Any, sidecar_url: str) -> None:
        self._inner = inner
        self._sidecar_url = sidecar_url.rstrip("/")
        self.records: list[RouteResponse] = []

    def route(self, req: RouteRequest, *, timeout_sec: float | None = None) -> RouteResponse:
        t0 = time.perf_counter()
        if hasattr(self._inner, "route"):
            if timeout_sec is not None and _accepts_kwarg(self._inner.route, "timeout_sec"):
                raw = self._inner.route(req, timeout_sec=float(timeout_sec))
            else:
                raw = self._inner.route(req)
        elif hasattr(self._inner, "post"):
            payload = req.model_dump(mode="json")
            has_base = getattr(self._inner, "base_url", None)
            target = "/v1/route" if has_base else f"{self._sidecar_url}/v1/route"
            post_kwargs: dict[str, Any] = {"json": payload}
            if timeout_sec is not None and (
                isinstance(self._inner, httpx.Client)
                or _accepts_kwarg(self._inner.post, "timeout")
            ):
                post_kwargs["timeout"] = min(10.0, max(0.05, float(timeout_sec)))
            http_resp = self._inner.post(target, **post_kwargs)
            if hasattr(http_resp, "raise_for_status"):
                http_resp.raise_for_status()
            raw = http_resp.json() if hasattr(http_resp, "json") else http_resp
        elif callable(self._inner):
            try:
                raw = self._inner(req)
            except TypeError:
                raw = self._inner(req.model_dump(mode="json"))
        else:
            raise TypeError("route_client must provide .route/.post or be callable")

        wall_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        parsed = raw if isinstance(raw, RouteResponse) else RouteResponse.model_validate(raw)
        if parsed.local_latency_ms <= 0.0 and wall_ms > 0.0 and not parsed.clef_called:
            parsed = parsed.model_copy(update={"local_latency_ms": round(wall_ms, 3)})
        self.records.append(parsed)
        return parsed


def _load_or_mock_config(
    workspace_dir: Path, drill_dir: Path, *, live_replay: bool
) -> LoadedConfig:
    cfg_path = workspace_dir / "docs" / "config.yaml"
    if not cfg_path.is_file():
        if live_replay:
            raise FileNotFoundError(f"Config file not found for live replay: {cfg_path}")
        cfg_path = drill_dir / "config.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")

    if live_replay:
        return load_config(cfg_path)

    raw_text = cfg_path.read_text(encoding="utf-8")
    env_map: dict[str, str] = {}
    for var_name in _ENV_PLACEHOLDER_RE.findall(raw_text):
        env_map[var_name] = (
            "https://mock.local/ai/run/" if "URL" in var_name.upper() else f"mock-{var_name.lower()}"
        )
    return load_config(cfg_path, env=env_map)


def _clone_bundle(
    source_dir: Path,
    dest_dir: Path,
    *,
    policy_version: str,
    mode: Literal["copy", "always_strong", "always_flash_bad"],
) -> str:
    """Clone a frozen bundle or construct a family-agnostic constant-tree baseline/bad stub."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dest_dir / item.name)

    policy_doc = json.loads((dest_dir / "routing_policy.json").read_text(encoding="utf-8"))
    if mode == "copy" and str(policy_doc.get("policy_version")) == policy_version:
        return str(policy_doc["bundle_sha256"])

    questions_doc = json.loads((dest_dir / "questions.json").read_text(encoding="utf-8"))
    q_sha = str(questions_doc["questions_sha256"])
    n_features = sum(len(q.get("options", [])) for q in questions_doc["questions"])
    model_path = dest_dir / "model.joblib"

    if mode != "copy":
        active = list(policy_doc["active_actions"])
        if not active:
            raise ValueError("Policy bundle active_actions must be non-empty")
        strong_key = str(policy_doc.get("strong_anchor_action") or active[0])
        flash_key = str(
            policy_doc.get("flash_anchor_action") or (active[1] if len(active) > 1 else active[0])
        )
        if mode == "always_strong":
            chosen_key = strong_key
        else:
            chosen_key = (
                flash_key
                if (flash_key != strong_key or len(active) == 1)
                else next((a for a in active if a != strong_key), active[0])
            )
        target_vec = np.array(
            [0.99 if act == chosen_key else 0.05 for act in active],
            dtype=np.float64,
        )
        X_stub = np.zeros((2, max(1, n_features)), dtype=np.float64)
        stub_tree = DecisionTreeClassifier(max_depth=1, random_state=7).fit(
            X_stub, np.array([0, 0], dtype=int)
        )
        leaf_id = int(stub_tree.apply(X_stub[:1])[0])
        joblib.dump(
            {
                "family": "sparse_tree_1_2",
                "estimator": stub_tree,
                "leaf_posteriors": {leaf_id: target_vec.copy()},
                "priors": target_vec.copy(),
            },
            model_path,
            compress=0,
        )
        policy_doc["winner_family"] = "sparse_tree_1_2"

    policy_doc["policy_version"] = policy_version
    bundle_sha = compute_bundle_sha256(policy_doc, q_sha, model_path.read_bytes())
    policy_doc["bundle_sha256"] = bundle_sha
    (dest_dir / "routing_policy.json").write_text(
        json.dumps(policy_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_doc = json.loads((dest_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_doc["policy_version"] = policy_version
    manifest_doc["bundle_sha256"] = bundle_sha
    if "winner_family" in manifest_doc:
        manifest_doc["winner_family"] = policy_doc.get("winner_family", "sparse_tree_1_2")
    if "model_joblib_sha256" in manifest_doc:
        manifest_doc["model_joblib_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (dest_dir / "manifest.json").write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bundle_sha


def _prepare_real_drill_inputs(
    workspace_dir: Path,
    drill_dir: Path,
    *,
    use_mock_replay_tasks: bool,
) -> dict[str, Any]:
    real_v1 = workspace_dir / "data" / "registry" / "v1"
    res_pq = workspace_dir / "data" / "processed" / "benchmark_results.parquet"
    feat_pq = workspace_dir / "data" / "processed" / "clef_features.parquet"
    mf_path = workspace_dir / "data" / "dataset_split_manifest.json"
    pricing_path = workspace_dir / "data" / "pricing_table.json"
    judge_cache = workspace_dir / "data" / "processed" / "shift_router_judge_preds.json"
    tasks_jsonl = workspace_dir / "data" / "replay_tasks" / "tasks.jsonl"

    reg_dir = drill_dir / "registry"
    _clone_bundle(real_v1, reg_dir / "v1", policy_version="v1", mode="copy")
    _clone_bundle(real_v1, reg_dir / "v0_baseline", policy_version="v0_baseline", mode="always_strong")
    v_bad_sha = _clone_bundle(real_v1, reg_dir / "v_bad", policy_version="v_bad", mode="always_flash_bad")

    replay_tasks = (
        build_mock_simulation_tasks()
        if use_mock_replay_tasks
        else load_replay_tasks(tasks_jsonl)
    )
    return {
        "registry_dir": reg_dir,
        "base_dir": reg_dir / "v0_baseline",
        "cand_dir": reg_dir / "v1",
        "bad_dir": reg_dir / "v_bad",
        "bad_sha": v_bad_sha,
        "results_pq": res_pq,
        "features_pq": feat_pq,
        "manifest_path": mf_path,
        "pricing_path": pricing_path,
        "judge_preds": None,
        "judge_cache_path": judge_cache if judge_cache.is_file() else None,
        "replay_tasks": replay_tasks,
    }


def _seed_bucket_sessions(
    store: SQLiteStore,
    *,
    rollout_id: str,
    prefix: str,
    count: int,
    bucket: Literal["stable", "canary"],
    policy_version: str,
    start_ts: float,
    execution_cost_usd: float,
    cache_hit_ratio: float,
    misroute_count: int = 0,
) -> None:
    for idx in range(count):
        sid = f"{prefix}-{idx:03d}"
        ts = start_ts + idx * 10.0
        store.save_session_assignment(rollout_id, sid, bucket, policy_version, assigned_at=ts)
        is_bad = idx < misroute_count
        store.insert_routing_decision(
            trace_id=f"tr-{sid}",
            session_id=sid,
            rollout_id=rollout_id,
            policy_version=policy_version,
            bucket=bucket,
            selected_model="deepseek-flash" if bucket == "canary" else "claude-opus-5-5",
            thinking=None if bucket == "canary" else "max",
            decision_reason="min_expected_loss",
            clef_called=True,
            clef_probs={"requires_consulting_auxiliary_disk_docs": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
            classifier_cost_usd=0.0002,
            clef_latency_ms=4.0,
            local_latency_ms=1.2,
            created_at=ts,
        )
        store.insert_telemetry_event(
            trace_id=f"tr-{sid}",
            session_id=sid,
            policy_version=policy_version,
            bucket=bucket,
            route_source="sidecar_routed",
            selected_model="deepseek-flash" if bucket == "canary" else "claude-opus-5-5",
            thinking=None if bucket == "canary" else "max",
            misroute_suspected=is_bad,
            fallback_triggered=False,
            execution_cost_usd=execution_cost_usd,
            classifier_cost_usd=0.0002,
            cache_hit_ratio=cache_hit_ratio,
            cache_break_count=1 if cache_hit_ratio < 0.3 else 0,
            cache_break_wasted_usd=0.01 if cache_hit_ratio < 0.3 else 0.0,
            e2e_latency_ms=850.0,
            created_at=ts + 1.0,
        )


def _run_evolution_and_rollback_drill(
    drill_dir: Path,
    inputs: Mapping[str, Any],
) -> tuple[bool, bool, bool, dict[str, Any], dict[str, Any]]:
    base_dir: Path = inputs["base_dir"]
    cand_dir: Path = inputs["cand_dir"]
    bad_sha: str = inputs["bad_sha"]
    base_version = "v0_baseline"
    cand_version = "v1"

    cand_questions, _ = load_frozen_questions(cand_dir / "questions.json")
    question_count = len(cand_questions)
    all_questions_have_unclear = all("unclear" in q.options for q in cand_questions)

    db_path = drill_dir / "evolution_drill.sqlite"
    t0 = 1_700_000_000.0
    with SQLiteStore(db_path) as store:
        store.set_active_state(
            ActiveRolloutState(
                rollout_id="rollout-init",
                stable_version=base_version,
                canary_version=None,
                canary_ratio=0.0,
                stage="stable",
                stage_started_at=t0,
                updated_at=t0,
            )
        )

        # Stage 1a: seed >= 50 sidecar_routed events with realistic misroutes & mine packet.
        for idx in range(55):
            sid = f"seed-sess-{idx:03d}"
            tid = f"seed-tr-{idx:03d}"
            is_misroute = idx % 5 == 0
            ts = t0 + idx * 5.0
            store.insert_routing_decision(
                trace_id=tid,
                session_id=sid,
                rollout_id="rollout-init",
                policy_version=base_version,
                bucket="stable",
                selected_model="claude-opus-5-5",
                thinking="max",
                decision_reason="min_expected_loss",
                clef_called=True,
                clef_probs={q.id: {"yes": 0.2, "no": 0.75, "unclear": 0.05} for q in cand_questions},
                classifier_cost_usd=0.0002,
                clef_latency_ms=3.5,
                local_latency_ms=1.1,
                cache_break=is_misroute,
                created_at=ts,
            )
            store.insert_telemetry_event(
                trace_id=tid,
                session_id=sid,
                policy_version=base_version,
                bucket="stable",
                route_source="sidecar_routed",
                selected_model="claude-opus-5-5",
                thinking="max",
                misroute_suspected=is_misroute,
                fallback_triggered=False,
                execution_cost_usd=0.05,
                classifier_cost_usd=0.0002,
                cache_hit_ratio=0.45 if is_misroute else 0.85,
                cache_break_count=1 if is_misroute else 0,
                cache_break_wasted_usd=0.008 if is_misroute else 0.0,
                e2e_latency_ms=1200.0,
                extra={"escalated": is_misroute, "retry_count": 2 if is_misroute else 0},
                created_at=ts + 1.0,
            )

        packet_path = drill_dir / "misroute_packet.json"
        packet_summary = mine_misroute_packet(db_path, min_new_events=50, out_packet=packet_path)

        # Stage 1b: verify frozen_milestone_holdout anti-leakage guard & evaluate on auto_gate_val.
        holdout_leakage_blocked = False
        holdout_leakage_error = ""
        try:
            evaluate_evolution_gate(
                candidate_bundle=cand_dir,
                stable_bundle=base_dir,
                results_pq=inputs["results_pq"],
                features_pq=inputs["features_pq"],
                manifest_path=inputs["manifest_path"],
                eval_split="frozen_milestone_holdout",
                pricing_path=inputs["pricing_path"],
            )
        except ValueError as exc:
            holdout_leakage_error = str(exc)
            holdout_leakage_blocked = "leakage" in holdout_leakage_error.lower()

        gate = evaluate_evolution_gate(
            candidate_bundle=cand_dir,
            stable_bundle=base_dir,
            results_pq=inputs["results_pq"],
            features_pq=inputs["features_pq"],
            manifest_path=inputs["manifest_path"],
            eval_split="auto_gate_val",
            min_utility_gain=0.01,
            pricing_path=inputs["pricing_path"],
        )

        controller = RolloutController(store)
        t1 = t0 + 1000.0
        promoted_to_20 = promote_if_passed(gate, controller, cand_version, gate.candidate_sha256, now_ts=t1)
        state_20 = store.get_active_state()
        transitions: list[str] = ["canary_20"] if promoted_to_20 and state_20 and state_20.stage == "canary_20" else []

        # Stage 1c: canary_20 (>=10 sessions, >=12h) -> promote_to_50
        assert state_20 is not None
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c20-can", count=12,
            bucket="canary", policy_version=cand_version, start_ts=t1 + 60.0,
            execution_cost_usd=0.03, cache_hit_ratio=0.86,
        )
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c20-stb", count=12,
            bucket="stable", policy_version=base_version, start_ts=t1 + 60.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        t_50 = t1 + (12.0 * 3600.0) + 120.0
        tx_50 = controller.evaluate_and_transition(now_ts=t_50)
        if tx_50.action == "promote_to_50":
            transitions.append(tx_50.action)

        # Stage 1d: canary_50 (>=20 sessions, >=24h) -> promote_to_stable
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c50-can", count=22,
            bucket="canary", policy_version=cand_version, start_ts=t_50 + 60.0,
            execution_cost_usd=0.03, cache_hit_ratio=0.86,
        )
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c50-stb", count=22,
            bucket="stable", policy_version=base_version, start_ts=t_50 + 60.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        t_stable = t_50 + (24.0 * 3600.0) + 120.0
        tx_stable = controller.evaluate_and_transition(now_ts=t_stable)
        if tx_stable.action == "promote_to_stable":
            transitions.append(tx_stable.action)
        final_pos_state = store.get_active_state()

        positive_cycle_promoted = bool(
            packet_summary.meets_min_threshold
            and packet_summary.misroute_count > 0
            and holdout_leakage_blocked
            and gate.approved
            and promoted_to_20
            and tx_50.action == "promote_to_50"
            and tx_stable.action == "promote_to_stable"
            and final_pos_state is not None
            and final_pos_state.stable_version == cand_version
            and final_pos_state.canary_version is None
        )

        # Stage 2: Fault Injection (anti-flapping hold + cache/cost collapse rollback + SHA-256 blacklist)
        t_fault0 = t_stable + 600.0
        controller.register_candidate("v_bad", bad_sha, now_ts=t_fault0)
        fault_state = store.get_active_state()
        assert fault_state is not None

        # 2a: Small-sample noise (5 sessions, 1 misroute = 20%) must hold.
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-noise-can", count=5,
            bucket="canary", policy_version="v_bad", start_ts=t_fault0 + 10.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85, misroute_count=1,
        )
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-noise-stb", count=5,
            bucket="stable", policy_version=cand_version, start_ts=t_fault0 + 10.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        tx_noise = controller.evaluate_and_transition(now_ts=t_fault0 + 90.0)

        # 2b: Full-sample cache-collapse + cost-increase across >=10 distinct sessions -> rollback_and_block.
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-fail-can", count=7,
            bucket="canary", policy_version="v_bad", start_ts=t_fault0 + 150.0,
            execution_cost_usd=0.054, cache_hit_ratio=0.15,
        )
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-fail-stb", count=7,
            bucket="stable", policy_version=cand_version, start_ts=t_fault0 + 150.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        tx_rollback = controller.evaluate_and_transition(now_ts=t_fault0 + 300.0)
        post_rb_state = store.get_active_state()

        same_version_blocked = False
        retagged_sha_blocked = False
        try:
            controller.register_candidate("v_bad", bad_sha, now_ts=t_fault0 + 360.0)
        except ValueError as exc:
            same_version_blocked = "blocked" in str(exc).lower()
        try:
            controller.register_candidate("v_bad_retagged", bad_sha, now_ts=t_fault0 + 370.0)
        except ValueError as exc:
            retagged_sha_blocked = "blocked" in str(exc).lower()

        fault_injection_rolled_back = bool(
            tx_noise.action == "hold"
            and tx_rollback.action == "rollback_and_block"
            and "cache_drop_and_cost_increase" in tx_rollback.reason
            and post_rb_state is not None
            and post_rb_state.stable_version == cand_version
            and post_rb_state.canary_version is None
            and post_rb_state.canary_ratio == 0.0
        )
        blocked_faulty_version = bool(
            same_version_blocked
            and retagged_sha_blocked
            and store.is_version_blocked("v_bad", bad_sha)
            and store.is_version_blocked("v_bad_retagged", bad_sha)
        )

    pos_evidence = {
        "base_version": base_version,
        "promoted_version": cand_version,
        "question_count": question_count,
        "all_questions_have_unclear": all_questions_have_unclear,
        "holdout_leakage_blocked": holdout_leakage_blocked,
        "holdout_leakage_error": holdout_leakage_error,
        "misroute_packet": {
            "total_sidecar_events": packet_summary.total_sidecar_events,
            "misroute_count": packet_summary.misroute_count,
            "meets_min_threshold": packet_summary.meets_min_threshold,
            "cache_break_events": packet_summary.cache_break_events,
        },
        "gate": gate.model_dump(mode="json"),
        "transitions": transitions,
        "canary_50_sessions": tx_stable.canary_metrics.sessions if tx_stable.canary_metrics else 0,
    }
    fi_evidence = {
        "faulty_version": "v_bad",
        "faulty_bundle_sha256": bad_sha,
        "small_sample_noise_action": tx_noise.action,
        "small_sample_noise_sessions": tx_noise.canary_metrics.sessions if tx_noise.canary_metrics else 0,
        "rollback_action": tx_rollback.action,
        "rollback_reason": tx_rollback.reason,
        "reverted_to_stable_version": post_rb_state.stable_version if post_rb_state else None,
        "canary_version_after_rollback": post_rb_state.canary_version if post_rb_state else "unknown",
        "same_version_reregister_blocked": same_version_blocked,
        "retagged_sha_reregister_blocked": retagged_sha_blocked,
    }
    return (
        positive_cycle_promoted,
        fault_injection_rolled_back,
        blocked_faulty_version,
        pos_evidence,
        fi_evidence,
    )


def _evaluate_clef_compliance(
    records: Sequence[tuple[int, str]],
    expected_clef_calls: int | None = None,
) -> tuple[bool, int]:
    """Verify <=1 Clef call/turn: 0 only on short-circuit Fail-Closed, 1 otherwise."""
    actual_clef_calls = sum(1 for c, _ in records if c == 1)
    if not records:
        return False, 0
    for clef_called, reason in records:
        if clef_called == 0:
            if reason not in _SHORT_CIRCUIT_REASONS:
                return False, actual_clef_calls
        elif clef_called == 1:
            if reason in _SHORT_CIRCUIT_REASONS:
                return False, actual_clef_calls
        else:
            return False, actual_clef_calls
    if expected_clef_calls is not None and actual_clef_calls != expected_clef_calls:
        return False, actual_clef_calls
    return True, actual_clef_calls


def _collect_route_telemetry(
    config: LoadedConfig,
    *,
    db_path: Path | None,
    observed_client: _ObservedRouteClient | None,
    mock_jev: DryRunJevClient | None,
    expected_route_calls: int | None = None,
) -> dict[str, Any]:
    """Collect real Control Plane latency, Clef call compliance, and Neon-0 verification."""
    decision_model_id = config.decision_model.model_id
    exec_model_ids = {a.model_id for a in config.execution_actions}
    neon_count = 1 if "neon" in decision_model_id.lower() else 0
    if decision_model_id in exec_model_ids:
        neon_count += 1

    if observed_client is not None:
        responses = observed_client.records
        latencies = [float(r.local_latency_ms) for r in responses]
        clef_records = [(1 if r.clef_called else 0, str(r.decision_reason)) for r in responses]
        for r in responses:
            if "neon" in str(r.decision_reason).lower() or "neon" in str(r.selected_model).lower():
                neon_count += 1
        clef_ok, clef_calls = _evaluate_clef_compliance(clef_records, expected_clef_calls=None)
    else:
        assert db_path is not None
        with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
            rd_rows = conn.execute(
                "SELECT local_latency_ms, clef_called, decision_reason, selected_model FROM routing_decisions"
            ).fetchall()
            te_rows = conn.execute(
                "SELECT selected_model, extra_json FROM telemetry_events"
            ).fetchall()
        latencies = [float(r[0]) for r in rd_rows if r[0] is not None]
        clef_records = [(int(r[1]), str(r[2] or "")) for r in rd_rows]
        for _, _, reason, sel_model in rd_rows:
            if "neon" in str(reason or "").lower() or "neon" in str(sel_model or "").lower():
                neon_count += 1
        for sel_model, extra_json in te_rows:
            if "neon" in str(sel_model or "").lower() or "neon" in str(extra_json or "").lower():
                neon_count += 1
        expected_calls = mock_jev.calls if mock_jev is not None else None
        clef_ok, clef_calls = _evaluate_clef_compliance(clef_records, expected_clef_calls=expected_calls)

    if expected_route_calls is not None and expected_route_calls > 0:
        if len(clef_records) != expected_route_calls:
            clef_ok = False

    p95 = _percentile(latencies, 95.0)
    return {
        "control_plane_local_p95_ms": float(p95) if p95 is not None else 0.0,
        "online_clef_compliant": clef_ok,
        "online_clef_calls_observed": clef_calls,
        "online_route_decisions": len(clef_records),
        "expected_route_calls": expected_route_calls,
        "online_neon_calls": neon_count,
        "decision_model_id": decision_model_id,
    }


def _evaluate_redlines(
    *,
    replay_mode: ReplayMode,
    stage4_live_replay_executed: bool,
    stage4_replay_mode_valid: bool | None = None,
    positive_cycle_promoted: bool,
    fault_injection_rolled_back: bool,
    blocked_faulty_version: bool,
    holdout_leakage_blocked: bool,
    small_sample_noise_held: bool,
    accuracy_drop_pp: float,
    cost_reduction_pct: float,
    strict_accuracy_drop_pp: float,
    strict_cost_reduction_pct: float,
    replay_report: ReplayReport,
    control_plane_local_p95_ms: float,
    question_count: int,
    all_questions_have_unclear: bool,
    online_clef_compliant: bool,
    online_clef_calls_observed: int,
    online_route_decisions: int,
    online_neon_calls: int,
) -> tuple[bool, dict[str, Any]]:
    ad = replay_report.arms["adaptive_router"]
    strong = replay_report.arms["all_strong"]

    replay_acc_drop_pp = round((strong.pass_rate - ad.pass_rate) * 100.0, 4)
    if (
        ad.cost_per_successful_task is not None
        and strong.cost_per_successful_task is not None
        and strong.cost_per_successful_task > 0.0
    ):
        replay_cost_red_pct = round(
            (1.0 - ad.cost_per_successful_task / strong.cost_per_successful_task) * 100.0, 4
        )
    else:
        replay_cost_red_pct = -100.0
    replay_cache_drop_pp = round((strong.cache_hit_ratio - ad.cache_hit_ratio) * 100.0, 4)
    replay_latency_ok = ad.median_e2e_latency_ms <= max(strong.median_e2e_latency_ms * 1.05, 1.0)
    raw_mode_valid = (
        replay_mode in ("live_replay", "dry_run_fixture", "custom_client")
        if stage4_replay_mode_valid is None
        else bool(stage4_replay_mode_valid)
    )
    effective_mode_valid = (
        raw_mode_valid
        and replay_mode in ("live_replay", "dry_run_fixture", "custom_client")
        and (replay_mode != "live_replay" or bool(stage4_live_replay_executed))
    )

    checks = {
        "stage4_replay_mode_valid": effective_mode_valid,
        "positive_cycle_promoted": positive_cycle_promoted,
        "fault_injection_rolled_back": fault_injection_rolled_back,
        "blocked_faulty_version": blocked_faulty_version,
        "holdout_leakage_blocked": holdout_leakage_blocked,
        "small_sample_noise_held": small_sample_noise_held,
        "offline_full_accuracy_drop_le_3pp": accuracy_drop_pp <= 3.0,
        "offline_full_cost_reduction_ge_30pct": cost_reduction_pct >= 30.0,
        "offline_strict_accuracy_drop_le_3pp": strict_accuracy_drop_pp <= 3.0,
        "offline_strict_cost_reduction_ge_30pct": strict_cost_reduction_pct >= 30.0,
        "replay_accuracy_drop_le_3pp": replay_acc_drop_pp <= 3.0,
        "replay_cost_reduction_ge_30pct": replay_cost_red_pct >= 30.0,
        "replay_cache_collapse_le_10pp": replay_cache_drop_pp <= 10.0 and ad.cache_hit_ratio > 0.0,
        "replay_median_e2e_latency_le_strong": replay_latency_ok,
        "control_plane_local_p95_le_30ms": control_plane_local_p95_ms <= 30.0,
        "question_count_le_9_with_unclear": (1 <= question_count <= 9) and all_questions_have_unclear,
        "online_clef_calls_per_turn_eq_1": online_clef_compliant,
        "online_neon_calls_eq_0": online_neon_calls == 0,
    }
    redlines = {
        **checks,
        "stage4_live_replay_executed": bool(stage4_live_replay_executed and replay_mode == "live_replay"),
        "replay_mode": replay_mode,
        "replay_accuracy_drop_pp": replay_acc_drop_pp,
        "replay_cost_reduction_pct": replay_cost_red_pct,
        "replay_cache_drop_pp": replay_cache_drop_pp,
        "replay_strong_median_e2e_latency_ms": strong.median_e2e_latency_ms,
        "control_plane_local_p95_ms": round(control_plane_local_p95_ms, 3),
        "question_count": question_count,
        "all_questions_have_unclear": all_questions_have_unclear,
        "online_clef_calls_per_turn": 1 if online_clef_compliant else 0,
        "online_clef_calls_observed": online_clef_calls_observed,
        "online_route_decisions": online_route_decisions,
        "online_neon_calls": online_neon_calls,
    }
    return all(checks.values()), redlines


def _format_offline_scope_table(scope_dict: Mapping[str, Any]) -> list[str]:
    lines = [
        f"### `{scope_dict['scope_name']}` (`n={scope_dict['n_tasks']}`, strong=`{scope_dict['strong_anchor_action']}`)",
        "",
        "| Arm | Pass Rate (95% CI) | Delta vs Strong (pp, 95% CI) | Cost / Success (95% CI) | Classifier Cost ($) | Cost Reduction | Fallbacks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, m in scope_dict["arms"].items():
        p_ci = m["pass_rate_ci95"]
        d_ci = m["delta_vs_strong_ci95_pp"]
        c_ci = m["cost_per_success_ci95"]
        lines.append(
            f"| `{arm_name}` | {m['pass_rate']:.4f} [{p_ci[0]:.4f}, {p_ci[1]:.4f}] | "
            f"{m['delta_vs_strong_pp']:+.2f} [{d_ci[0]:+.2f}, {d_ci[1]:+.2f}] | "
            f"${m['cost_per_successful_task']:.2f} [${c_ci[0]:.2f}, ${c_ci[1]:.2f}] | "
            f"${m['classifier_cost_usd']:.4f} | {m['cost_reduction_vs_strong_pct']:+.1f}% | {m['fallback_count']} |"
        )
    lines.append("")
    return lines


def _format_drop_pp(drop_pp: float) -> str:
    delta = -float(drop_pp)
    if abs(delta) < 1e-9:
        delta = 0.0
    if drop_pp >= -1e-9:
        val = 0.0 if abs(drop_pp) < 1e-9 else float(drop_pp)
        return f"{val:.2f} pp drop (delta {delta:+.2f} pp)"
    return f"{abs(drop_pp):.2f} pp gain (delta {delta:+.2f} pp)"


def _format_pareto_comparison_section(
    off: Mapping[str, Any],
    rep: Mapping[str, Any],
) -> list[str]:
    rows: list[str] = []
    for label, scope_key in (
        ("`frozen_milestone_holdout (full_split)`", "full_split"),
        ("`frozen_milestone_holdout (strict_common_intersection)`", "strict_intersection"),
    ):
        arms = off.get(scope_key, {}).get("arms", {})
        if "adaptive_router" in arms and "original_dsh_shift_router" in arms:
            ad = arms["adaptive_router"]
            sr = arms["original_dsh_shift_router"]
            pass_delta_pp = (float(ad["pass_rate"]) - float(sr["pass_rate"])) * 100.0
            sr_cps = float(sr["cost_per_successful_task"])
            ad_cps = float(ad["cost_per_successful_task"])
            cps_red = ((sr_cps - ad_cps) / sr_cps * 100.0) if sr_cps > 0.0 else 0.0
            rows.append(
                f"| {label} | {ad['pass_rate']:.4f} / ${ad_cps:.2f} | "
                f"{sr['pass_rate']:.4f} / ${sr_cps:.2f} | {pass_delta_pp:+.2f} pp | {cps_red:+.1f}% |"
            )

    rep_arms = rep.get("arms", {})
    if "adaptive_router" in rep_arms and "shift_router_orig" in rep_arms:
        ad_r = rep_arms["adaptive_router"]
        sr_r = rep_arms["shift_router_orig"]
        pass_delta_pp = (float(ad_r["pass_rate"]) - float(sr_r["pass_rate"])) * 100.0
        ad_cps_r = ad_r.get("cost_per_successful_task")
        sr_cps_r = sr_r.get("cost_per_successful_task")
        ad_cps_str = f"${ad_cps_r:.4f}" if ad_cps_r is not None else "N/A"
        sr_cps_str = f"${sr_cps_r:.4f}" if sr_cps_r is not None else "N/A"
        if ad_cps_r is not None and sr_cps_r is not None and sr_cps_r > 0.0:
            cps_red_str = f"{((sr_cps_r - ad_cps_r) / sr_cps_r * 100.0):+.1f}%"
        else:
            cps_red_str = "N/A"
        rows.append(
            f"| `stage4_replay (shift_router_orig)` | {ad_r['pass_rate']:.4f} / {ad_cps_str} | "
            f"{sr_r['pass_rate']:.4f} / {sr_cps_str} | {pass_delta_pp:+.2f} pp | {cps_red_str} |"
        )

    if not rows:
        return []
    return [
        "### Pareto Comparison (`adaptive_router` vs `original_dsh_shift_router`)",
        "",
        "| Scope | `adaptive_router` Pass / CPS | `original_dsh_shift_router` Pass / CPS | Pass Delta (pp) | CPS Reduction vs `shift_router` |",
        "| :--- | :---: | :---: | :---: | :---: |",
        *rows,
        "",
    ]


def _format_acceptance_markdown(summary: AcceptanceSummary) -> str:
    ev = summary.evidence
    pos = ev["positive_cycle"]
    fi = ev["fault_injection"]
    off = ev["offline_holdout"]
    rep = ev["replay"]
    red = ev["redlines"]

    verdict_badge = "PASS (`all_targets_met=True`)" if summary.all_targets_met else "FAIL (`all_targets_met=False`)"
    lines: list[str] = [
        "# dsh-smartsaver v1.0 结项验收报告 (Acceptance Drill Report)",
        "",
    ]
    if summary.replay_mode == "simulated_mock":
        lines.extend(
            [
                "> **[SIMULATED_MOCK_REPLAY] 警告：** Stage 4 受控回放运行于离线模拟模式 (`--mock-replay`)，未执行 `docs/config.yaml` 真实 API 多轮回放；因此 `stage4_live_replay_executed=False` 且 `stage4_replay_mode_valid=False` (`all_targets_met=False`)，不可作为真实上线结项签收凭证（Stage 1–3 仍为真实冻结产物实测结果）。",
                "",
            ]
        )
    elif summary.replay_mode == "dry_run_fixture":
        lines.extend(
            [
                "> **[DRY_RUN_FIXTURES] 提示：** 当前运行于合成夹具演练模式 (`--dry-run-fixtures`)，Stage 1–4 均使用确定性合成数据集与模拟 LLM/Clef 夹具完成校验（`stage4_live_replay_executed=False`、`stage4_replay_mode_valid=True`），不可替代真实工作区 API 终测签收。",
                "",
            ]
        )
    lines.extend(
        [
            f"- **总验收结论 (Verdict):** {verdict_badge}",
            f"- **回放模式 (Replay Mode):** `replay_mode={summary.replay_mode}`, `dry_run={ev['mode']['dry_run_fixtures']}`, `live_replay={ev['mode']['live_replay']}`, `judge_mode={off['shift_router_judge_mode']}`",
            f"- **Bundle SHA-256:** `{off['bundle_sha256']}` (`winner_family={off['winner_family']}`)",
            "",
            "## 1. 第 6 节工程红线核验矩阵 (Spec §6 Engineering Targets)",
            "",
            "| 验收指标 | 目标红线 | 实测结果 | 达标 |",
            "| :--- | :--- | :--- | :---: |",
            f"| Stage 4 回放模式与真实执行校验 | `live_replay` / `dry_run_fixture` / `custom_client` (`!= simulated_mock`) | `replay_mode={summary.replay_mode}`, `live_executed={red['stage4_live_replay_executed']}` | {'PASS' if red['stage4_replay_mode_valid'] else 'FAIL'} |",
            f"| 离线全量成功率降幅 (`full_split`) | `<= 3.0 pp` | `{_format_drop_pp(summary.accuracy_drop_pp)}` | {'PASS' if red['offline_full_accuracy_drop_le_3pp'] else 'FAIL'} |",
            f"| 离线严格公共交集成功率降幅 (`strict_common_intersection`) | `<= 3.0 pp` | `{_format_drop_pp(summary.strict_intersection_accuracy_drop_pp)}` | {'PASS' if red['offline_strict_accuracy_drop_le_3pp'] else 'FAIL'} |",
            f"| 离线全量单成功任务总成本降幅 (含分类器) | `>= 30.0%` | `{summary.cost_reduction_pct:+.1f}%` | {'PASS' if red['offline_full_cost_reduction_ge_30pct'] else 'FAIL'} |",
            f"| 离线严格公共交集成本降幅 (含分类器) | `>= 30.0%` | `{summary.strict_intersection_cost_reduction_pct:+.1f}%` | {'PASS' if red['offline_strict_cost_reduction_ge_30pct'] else 'FAIL'} |",
            f"| 受控任务 {rep['repeats']}-repeat 成功率降幅 (`adaptive_router` vs `all_strong`) | `<= 3.0 pp` (`All-N={summary.replay_all_repeats_pass_rate:.1%}`) | `{_format_drop_pp(red['replay_accuracy_drop_pp'])}` | {'PASS' if red['replay_accuracy_drop_le_3pp'] else 'FAIL'} |",
            f"| 受控任务单成功任务总成本降幅 (含 `classifier_cost_usd`) | `>= 30.0%` (`clf=${summary.replay_classifier_cost_usd:.4f}`) | `{red['replay_cost_reduction_pct']:+.1f}%` | {'PASS' if red['replay_cost_reduction_ge_30pct'] else 'FAIL'} |",
            f"| Prompt Cache 命中率保护 (`cache_hit_ratio`) | 较强模型下降 `<= 10.0 pp` | `{summary.replay_cache_hit_ratio:.1%}` (`{_format_drop_pp(red['replay_cache_drop_pp'])}`) | {'PASS' if red['replay_cache_collapse_le_10pp'] else 'FAIL'} |",
            f"| 端到端中位耗时 (`median_e2e_latency_ms`) | 持平或优于 `all_strong` | `{summary.replay_median_e2e_latency_ms:.1f} ms` vs `{red['replay_strong_median_e2e_latency_ms']:.1f} ms` | {'PASS' if red['replay_median_e2e_latency_le_strong'] else 'FAIL'} |",
            f"| 控制面纯本地推理 P95 延迟 | `<= 30.0 ms` | `{red['control_plane_local_p95_ms']:.2f} ms` | {'PASS' if red['control_plane_local_p95_le_30ms'] else 'FAIL'} |",
            f"| 在线分类调用 / Neon 调用 / 问题数 (`unclear`) | `Clef<=1/turn`, `Neon=0`, `<=9` 问含 `unclear` | `Clef_ok={red['online_clef_calls_per_turn_eq_1']}` (`{red['online_clef_calls_observed']}/{red['online_route_decisions']}`), `Neon={red['online_neon_calls']}`, `Q={red['question_count']}` (`unclear={red['all_questions_have_unclear']}`) | {'PASS' if red['question_count_le_9_with_unclear'] and red['online_clef_calls_per_turn_eq_1'] and red['online_neon_calls_eq_0'] else 'FAIL'} |",
            f"| 正循环自动晋级 (`auto_gate_val` -> `20%->50%->stable`) | 全阶段晋级成功 + 防 Holdout 泄漏 | `{pos['transitions']}`, `holdout_blocked={pos['holdout_leakage_blocked']}` | {'PASS' if summary.positive_cycle_promoted else 'FAIL'} |",
            f"| 故障注入熔断回滚与 SHA-256 拉黑 | 小样本 `hold` + 故障 `rollback_and_block` + 拉黑拦截 | `{fi['small_sample_noise_action']}` -> `{fi['rollback_action']}` (retagged blocked={fi['retagged_sha_reregister_blocked']}) | {'PASS' if summary.fault_injection_rolled_back and summary.blocked_faulty_version else 'FAIL'} |",
            "",
            "## 2. 离线一次性终测 (`frozen_milestone_holdout`, 含 Bootstrap 95% CI)",
            "",
        ]
    )
    lines.extend(_format_offline_scope_table(off["full_split"]))
    lines.extend(_format_offline_scope_table(off["strict_intersection"]))
    lines.extend(_format_pareto_comparison_section(off, rep))

    lines.extend(
        [
            f"## 3. 受控可验证任务 {rep['repeats']}-Repeat 四基线对照回放 (`total_tasks={rep['total_tasks']}`, `replay_mode={summary.replay_mode}`)",
            "",
            "| Arm | Pass Rate | All-N Pass | Exec Cost ($) | `classifier_cost_usd` ($) | Total Cost ($) | Cost / Success ($) | `median_e2e_latency_ms` | `cache_hit_ratio` | Timeouts |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm_name, m in rep["arms"].items():
        cps_str = f"${m['cost_per_successful_task']:.4f}" if m["cost_per_successful_task"] is not None else "N/A"
        lines.append(
            f"| `{arm_name}` | {m['passed_attempts']}/{m['attempts']} ({m['pass_rate']:.1%}) | "
            f"{m['all_repeats_passed_tasks']}/{m['total_tasks']} ({m['all_repeats_pass_rate']:.1%}) | "
            f"${m['execution_cost_usd']:.4f} | ${m['classifier_cost_usd']:.4f} | ${m['total_cost_usd']:.4f} | "
            f"{cps_str} | {m['median_e2e_latency_ms']:.1f} | {m['cache_hit_ratio']:.1%} | {m['timeout_count']} |"
        )
    lines.extend(
        [
            "",
            "## 4. 正循环自动进化演练证据 (Stage 1: Positive Auto-Evolution Cycle)",
            "",
            f"- **误路由遥测挖掘 (`mine_misroute_packet`):** `total_sidecar_events={pos['misroute_packet']['total_sidecar_events']}`, `misroute_count={pos['misroute_packet']['misroute_count']}`, `meets_min_threshold={pos['misroute_packet']['meets_min_threshold']}`, `cache_break_events={pos['misroute_packet']['cache_break_events']}`",
            f"- **Holdout 防泄漏拦截:** `holdout_leakage_blocked={pos['holdout_leakage_blocked']}` (`{pos['holdout_leakage_error']}`)",
            f"- **`auto_gate_val` 离线门禁:** `approved={pos['gate']['approved']}`, `n_eval_tasks={pos['gate']['n_eval_tasks']}`, `accuracy_delta_pp={pos['gate']['accuracy_delta_pp']:+.4f}pp`, `utility_gain={pos['gate']['utility_gain']:+.6f}` (`{pos['gate']['reason']}`)",
            f"- **灰度状态机跃迁:** `{' -> '.join(pos['transitions'])}` (`base={pos['base_version']}` -> `stable={pos['promoted_version']}`)",
            "",
            "## 5. 故障注入熔断回滚与拉黑演练证据 (Stage 2: Fault-Injection Rollback & SHA-256 Blacklist)",
            "",
            f"- **抗抖动验证 (小样本噪声 5 sessions / 1 misroute):** `action={fi['small_sample_noise_action']}` (`sessions={fi['small_sample_noise_sessions']}`)",
            f"- **故障熔断触发 (>=10 sessions 缓存塌缩 + 成本上升):** `action={fi['rollback_action']}`, `reason={fi['rollback_reason']}`",
            f"- **原子回滚验证:** `stable_version={fi['reverted_to_stable_version']}`, `canary_version={fi['canary_version_after_rollback']}`",
            f"- **版本与 SHA-256 永久拉黑验证:** `faulty_sha256={fi['faulty_bundle_sha256']}`, `same_version_blocked={fi['same_version_reregister_blocked']}`, `retagged_sha_blocked={fi['retagged_sha_reregister_blocked']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _resolve_replay_mode(
    *,
    dry_run_fixtures: bool,
    live_replay: bool | None,
    llm_client: Any,
) -> tuple[ReplayMode, bool, bool, bool]:
    """Resolve (replay_mode, effective_live_replay, stage4_live_replay_executed, stage4_replay_mode_valid)."""
    if dry_run_fixtures:
        return "dry_run_fixture", False, False, True
    if llm_client is not None:
        return "custom_client", bool(live_replay is True), False, True
    if live_replay is False:
        return "simulated_mock", False, False, False
    return "live_replay", True, True, True


def run_v1_acceptance_drill(
    workspace_dir: Path,
    out_markdown: Path,
    *,
    dry_run_fixtures: bool = False,
    replay_repeats: int = 3,
    llm_client: Any = None,
    route_client: Any = None,
    live_replay: bool | None = None,
) -> AcceptanceSummary:
    """Orchestrate isolated positive evolution, fault-injection rollback, holdout eval, and replay."""
    ws_dir = Path(workspace_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    out_md = Path(out_markdown)

    (
        replay_mode,
        effective_live_replay,
        stage4_live_replay_executed,
        stage4_replay_mode_valid,
    ) = _resolve_replay_mode(
        dry_run_fixtures=dry_run_fixtures,
        live_replay=live_replay,
        llm_client=llm_client,
    )

    with tempfile.TemporaryDirectory(prefix=".smartsaver_acceptance_", dir=ws_dir) as raw_tmp:
        drill_dir = Path(raw_tmp)
        inputs = (
            build_dry_run_fixtures(drill_dir)
            if dry_run_fixtures
            else _prepare_real_drill_inputs(
                ws_dir,
                drill_dir,
                use_mock_replay_tasks=(replay_mode == "simulated_mock"),
            )
        )

        # Stage 1 & 2: Isolated positive cycle + fault-injection rollback/blacklist.
        (
            positive_cycle_promoted,
            fault_injection_rolled_back,
            blocked_faulty_version,
            pos_evidence,
            fi_evidence,
        ) = _run_evolution_and_rollback_drill(drill_dir, inputs)

        # Stage 3: frozen_milestone_holdout 4-baseline evaluation (full + strict common intersection).
        shift_ref_dir = ws_dir / "references" / "dsh-shift-router"
        holdout_kwargs: dict[str, Any] = {
            "bundle_dir": inputs["cand_dir"],
            "results_pq": inputs["results_pq"],
            "features_pq": inputs["features_pq"],
            "manifest_path": inputs["manifest_path"],
            "split": "frozen_milestone_holdout",
            "pricing_path": inputs["pricing_path"],
            "shift_router_judge_preds": inputs["judge_preds"],
            "judge_cache_path": inputs["judge_cache_path"],
            "run_live_judge": False,
        }
        if shift_ref_dir.is_dir():
            holdout_kwargs["shift_router_ref_dir"] = shift_ref_dir
        holdout_report: BaselineComparisonReport = evaluate_four_baselines(**holdout_kwargs)

        full_ad = holdout_report.full_split.arms["adaptive_router"]
        strict_ad = holdout_report.strict_intersection.arms["adaptive_router"]
        accuracy_drop_pp = round(-float(full_ad.delta_vs_strong_pp), 4)
        cost_reduction_pct = round(float(full_ad.cost_reduction_vs_strong_pct), 4)
        strict_acc_drop_pp = round(-float(strict_ad.delta_vs_strong_pp), 4)
        strict_cost_red_pct = round(float(strict_ad.cost_reduction_vs_strong_pct), 4)

        # Stage 4: Controlled multi-turn replay across all 5 arms + real Control Plane latency telemetry.
        config = _load_or_mock_config(ws_dir, drill_dir, live_replay=effective_live_replay)
        pricing_map = _load_pricing_table(inputs["pricing_path"])
        effective_llm = (
            llm_client
            if llm_client is not None
            else (None if effective_live_replay else PrefixStatefulMockLLM(pricing_map))
        )
        replay_tasks: list[ReplayTask] = inputs["replay_tasks"]

        observed_route: _ObservedRouteClient | None = None
        sidecar_db: Path | None = None
        mock_jev: DryRunJevClient | None = None

        replay_kwargs: dict[str, Any] = {
            "tasks": replay_tasks,
            "config": config,
            "sidecar_url": "http://sidecar",
            "repeats": replay_repeats,
            "llm_client": effective_llm,
            "pricing_path": inputs["pricing_path"],
        }
        if shift_ref_dir.is_dir():
            replay_kwargs["shift_router_ref_dir"] = shift_ref_dir

        if route_client is not None:
            observed_route = _ObservedRouteClient(route_client, "http://sidecar")
            replay_kwargs["route_client"] = observed_route
            replay_report = run_four_baseline_replay(**replay_kwargs)
        else:
            sidecar_db = drill_dir / "replay_sidecar.sqlite"
            mock_jev = None if effective_live_replay else DryRunJevClient()
            with _ASGISidecarAdapter(
                config=config,
                registry_dir=inputs["registry_dir"],
                db_path=sidecar_db,
                pricing_path=inputs["pricing_path"],
                jev_client=mock_jev,
            ) as sidecar_adapter:
                replay_kwargs["route_client"] = sidecar_adapter
                replay_report = run_four_baseline_replay(**replay_kwargs)

        expected_route_calls = sum(
            r.route_calls for r in replay_report.attempts_log if r.arm == "adaptive_router"
        )
        route_telemetry = _collect_route_telemetry(
            config,
            db_path=sidecar_db,
            observed_client=observed_route,
            mock_jev=mock_jev,
            expected_route_calls=expected_route_calls,
        )
        all_targets_met, redlines = _evaluate_redlines(
            replay_mode=replay_mode,
            stage4_live_replay_executed=stage4_live_replay_executed,
            stage4_replay_mode_valid=stage4_replay_mode_valid,
            positive_cycle_promoted=positive_cycle_promoted,
            fault_injection_rolled_back=fault_injection_rolled_back,
            blocked_faulty_version=blocked_faulty_version,
            holdout_leakage_blocked=bool(pos_evidence["holdout_leakage_blocked"]),
            small_sample_noise_held=bool(fi_evidence["small_sample_noise_action"] == "hold"),
            accuracy_drop_pp=accuracy_drop_pp,
            cost_reduction_pct=cost_reduction_pct,
            strict_accuracy_drop_pp=strict_acc_drop_pp,
            strict_cost_reduction_pct=strict_cost_red_pct,
            replay_report=replay_report,
            control_plane_local_p95_ms=float(route_telemetry["control_plane_local_p95_ms"]),
            question_count=int(pos_evidence["question_count"]),
            all_questions_have_unclear=bool(pos_evidence["all_questions_have_unclear"]),
            online_clef_compliant=bool(route_telemetry["online_clef_compliant"]),
            online_clef_calls_observed=int(route_telemetry["online_clef_calls_observed"]),
            online_route_decisions=int(route_telemetry["online_route_decisions"]),
            online_neon_calls=int(route_telemetry["online_neon_calls"]),
        )

        ad_replay = replay_report.arms["adaptive_router"]
        evidence: dict[str, Any] = {
            "mode": {
                "dry_run_fixtures": dry_run_fixtures,
                "live_replay": effective_live_replay,
                "replay_mode": replay_mode,
            },
            "positive_cycle": pos_evidence,
            "fault_injection": fi_evidence,
            "offline_holdout": {
                "split": holdout_report.split,
                "bundle_sha256": holdout_report.bundle_sha256,
                "winner_family": holdout_report.winner_family,
                "shift_router_judge_mode": holdout_report.shift_router_judge_mode,
                "full_split": holdout_report.full_split.model_dump(mode="json"),
                "strict_intersection": holdout_report.strict_intersection.model_dump(mode="json"),
            },
            "replay": {
                "replay_mode": replay_mode,
                "repeats": replay_report.repeats,
                "total_tasks": replay_report.total_tasks,
                "arms": {k: v.model_dump(mode="json") for k, v in replay_report.arms.items()},
                "route_telemetry": route_telemetry,
            },
            "redlines": redlines,
        }

        summary = AcceptanceSummary(
            replay_mode=replay_mode,
            positive_cycle_promoted=positive_cycle_promoted,
            fault_injection_rolled_back=fault_injection_rolled_back,
            blocked_faulty_version=blocked_faulty_version,
            accuracy_drop_pp=accuracy_drop_pp,
            cost_reduction_pct=cost_reduction_pct,
            strict_intersection_accuracy_drop_pp=strict_acc_drop_pp,
            strict_intersection_cost_reduction_pct=strict_cost_red_pct,
            replay_all_repeats_pass_rate=float(ad_replay.all_repeats_pass_rate),
            replay_cache_hit_ratio=float(ad_replay.cache_hit_ratio),
            replay_classifier_cost_usd=float(ad_replay.classifier_cost_usd),
            replay_median_e2e_latency_ms=float(ad_replay.median_e2e_latency_ms),
            all_targets_met=all_targets_met,
            report_markdown_path=str(out_md),
            evidence=evidence,
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_format_acceptance_markdown(summary), encoding="utf-8")
    out_md.with_suffix(".json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the v1.0 acceptance drill (defaults to live replay unless --mock-replay or --dry-run-fixtures)."""
    parser = argparse.ArgumentParser(
        description=(
            "Run dsh-smartsaver v1.0 end-to-end acceptance drill. "
            "Defaults to live Stage 4 API replay on workspace artifacts unless --mock-replay or --dry-run-fixtures is passed."
        )
    )
    parser.add_argument("--workspace", type=Path, default=Path("."), help="Workspace root directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/v1_acceptance_report.md"),
        help="Destination Markdown report path",
    )
    parser.add_argument("--dry-run-fixtures", action="store_true", help="Run against fast synthetic fixtures")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--live-replay",
        action="store_true",
        help="Run Stage 4 against live API models from docs/config.yaml (default when --mock-replay and --dry-run-fixtures are omitted)",
    )
    mode_group.add_argument(
        "--mock-replay",
        action="store_true",
        help="Run Stage 4 with offline simulated mocks ([SIMULATED_MOCK_REPLAY], sets all_targets_met=False)",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Number of replay repeats per task/arm")
    args = parser.parse_args(list(argv) if argv is not None else None)

    live_flag: bool | None = None
    if args.mock_replay:
        live_flag = False
    elif args.live_replay:
        live_flag = True

    summary = run_v1_acceptance_drill(
        args.workspace,
        out_markdown=args.out,
        dry_run_fixtures=args.dry_run_fixtures,
        replay_repeats=args.repeats,
        live_replay=live_flag,
    )
    print(summary.model_dump_json(indent=2))
    return 0 if summary.all_targets_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
