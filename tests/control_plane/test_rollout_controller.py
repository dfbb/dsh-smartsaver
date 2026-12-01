from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from control_plane.api.app import create_app
from control_plane.config_loader.loader import LoadedConfig, load_config
from control_plane.jev_client.client import DecisionResult, QuestionSpec
from control_plane.jev_client.questions import compute_questions_sha256
from control_plane.policy_engine.engine import compute_bundle_sha256
from control_plane.rollout.bucketer import assign_bucket, hash_to_unit_interval
from control_plane.rollout.controller import (
    RolloutController,
    RolloutThresholds,
    TransitionAction,
)
from control_plane.storage.db import ActiveRolloutState, BucketName, SQLiteStore


def _make_rollout_env(
    tmp_path: Path,
    *,
    stable: str = "v1",
    canary: str | None = "v2",
    ratio: float = 0.20,
    started_at: float = 0.0,
    canary_sha: str | None = None,
    thresholds: RolloutThresholds | None = None,
) -> tuple[SQLiteStore, RolloutController]:
    store = SQLiteStore(tmp_path / "rollout.sqlite")
    store.set_active_state(
        ActiveRolloutState(
            rollout_id=f"rollout-{stable}",
            stable_version=stable,
            canary_version=None,
            canary_ratio=0.0,
            stage="stable",
            stage_started_at=started_at,
            updated_at=started_at,
        )
    )
    ctrl = RolloutController(store, thresholds=thresholds or RolloutThresholds())
    if canary is not None:
        sha = canary_sha or f"sha-{canary}"
        ctrl.register_candidate(canary, bundle_sha256=sha, now_ts=started_at)
        if ratio != 0.20:
            cur = store.get_active_state()
            assert cur is not None
            stage = "canary_50" if ratio >= 0.45 else "canary_20"
            store.set_active_state(
                ActiveRolloutState(
                    rollout_id=cur.rollout_id,
                    stable_version=cur.stable_version,
                    canary_version=cur.canary_version,
                    canary_ratio=ratio,
                    stage=stage,
                    stage_started_at=started_at,
                    updated_at=started_at,
                )
            )
    return store, ctrl


def _seed_bucket(
    store: SQLiteStore,
    bucket: BucketName,
    *,
    n: int,
    misroutes: int = 0,
    cost: float = 0.05,
    classifier_cost: float = 0.0,
    cache_hit: float | None = 0.80,
    route_source: str = "sidecar_routed",
    policy_version: str | None = None,
    created_at: float = 100.0,
    e2e_latency_ms: float | None = 250.0,
    errors: int = 0,
    clef_error: bool = False,
    control_plane_error: bool = False,
    session_prefix: str | None = None,
) -> None:
    state = store.get_active_state()
    resolved_ver = policy_version
    if resolved_ver is None and state is not None:
        resolved_ver = state.canary_version if bucket == "canary" else state.stable_version
    prefix = session_prefix or f"{bucket}-{int(created_at)}-{store.get_counts()['telemetry_events']}"
    for idx in range(n):
        is_misroute = idx < misroutes
        is_error = idx < errors
        sid = f"{prefix}-sess-{idx}"
        store.insert_telemetry_event(
            trace_id=f"{prefix}-trace-{idx}",
            session_id=sid,
            policy_version=resolved_ver,
            bucket=bucket,
            route_source=route_source,
            selected_model="deepseek-flash",
            thinking=None,
            misroute_suspected=is_misroute,
            fallback_triggered=False,
            execution_cost_usd=cost,
            classifier_cost_usd=classifier_cost,
            cache_hit_ratio=cache_hit,
            e2e_latency_ms=e2e_latency_ms,
            clef_error=(clef_error or is_error),
            control_plane_error=control_plane_error,
            created_at=created_at + idx * 0.01,
        )


def test_robust_circuit_breaker_ignores_5_sample_noise_and_trips_on_cache_or_quality_regression(
    tmp_path: Path,
) -> None:
    store, ctrl = _make_rollout_env(tmp_path, stable="v1", canary="v2", ratio=0.20)
    try:
        # 5 samples with 1 incidental misroute (20%) MUST hold, never false-trip.
        _seed_bucket(store, "stable", n=20, misroutes=1, cost=0.05, cache_hit=0.80)
        _seed_bucket(store, "canary", n=5, misroutes=1, cost=0.05, cache_hit=0.80)
        hold_res = ctrl.evaluate_and_transition(now_ts=1000.0)
        assert hold_res.action == "hold"

        # Grow to 12 canary samples: cache_hit drops -14pp (0.66 vs 0.80) and cost rises -> rollback + block.
        _seed_bucket(
            store,
            "canary",
            n=7,
            misroutes=0,
            cost=0.058,
            cache_hit=0.56,
            created_at=1100.0,
            session_prefix="canary-batch2",
        )
        res = ctrl.evaluate_and_transition(now_ts=2000.0)
        assert res.action == "rollback_and_block"
        assert "cache" in res.reason
        active = store.get_active_state()
        assert active is not None
        assert active.stable_version == "v1"
        assert active.canary_version is None
        assert active.canary_ratio == 0.0
        assert active.stage == "stable"

        with pytest.raises(ValueError, match="blocked"):
            ctrl.register_candidate("v2", bundle_sha256="sha-v2")
        with pytest.raises(ValueError, match="blocked"):
            ctrl.register_candidate("v2-retagged", bundle_sha256="sha-v2")
        with pytest.raises(ValueError, match="blocked"):
            ctrl.register_candidate("v2", bundle_sha256="sha-v2-different")
    finally:
        store.close()


def test_staged_promotion_20_to_50_to_stable_and_window_gating(tmp_path: Path) -> None:
    store, ctrl = _make_rollout_env(
        tmp_path, stable="v1", canary="v3", ratio=0.20, started_at=0.0
    )
    try:
        _seed_bucket(store, "stable", n=30, misroutes=2, cost=0.06, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store, "canary", n=12, misroutes=0, cost=0.04, cache_hit=0.82, created_at=20.0)

        # Too early (< 12h): must hold even with 12 sessions.
        assert ctrl.evaluate_and_transition(now_ts=11.5 * 3600).action == "hold"

        # >= 10 sessions and >= 12h -> promote to canary_50, preserving rollout_id and resetting stage_started_at.
        initial_rollout_id = store.get_active_state().rollout_id  # type: ignore[union-attr]
        res_50 = ctrl.evaluate_and_transition(now_ts=13 * 3600)
        assert res_50.action == "promote_to_50"
        s50 = store.get_active_state()
        assert s50 is not None
        assert s50.canary_ratio == 0.50
        assert s50.stage == "canary_50"
        assert s50.rollout_id == initial_rollout_id
        assert s50.stage_started_at == 13 * 3600

        # Old canary_20 sessions before 13*3600 must NOT count toward canary_50's 20-session threshold.
        _seed_bucket(
            store,
            "canary",
            n=19,
            misroutes=0,
            cost=0.04,
            cache_hit=0.81,
            created_at=14 * 3600,
            session_prefix="canary50-part1",
        )
        assert ctrl.evaluate_and_transition(now_ts=(13 + 25) * 3600).action == "hold"

        # Add 1 more session in canary_50 (>= 20 in window), check time gate (< 24h vs >= 24h).
        _seed_bucket(
            store,
            "canary",
            n=1,
            misroutes=1,
            cost=0.04,
            cache_hit=0.81,
            created_at=15 * 3600,
            session_prefix="canary50-part2",
        )
        assert ctrl.evaluate_and_transition(now_ts=(13 + 23.5) * 3600).action == "hold"

        res_stable = ctrl.evaluate_and_transition(now_ts=(13 + 25) * 3600)
        assert res_stable.action == "promote_to_stable"
        final_state = store.get_active_state()
        assert final_state is not None
        assert final_state.stable_version == "v3"
        assert final_state.canary_version is None
        assert final_state.canary_ratio == 0.0
        assert final_state.stage == "stable"
    finally:
        store.close()


def test_multi_turn_single_session_does_not_inflate_distinct_session_count(
    tmp_path: Path,
) -> None:
    store, ctrl = _make_rollout_env(tmp_path, stable="v1", canary="v2", ratio=0.20, started_at=0.0)
    try:
        _seed_bucket(store, "stable", n=20, misroutes=0, cost=0.04, cache_hit=0.85, created_at=10.0)
        # 1 session emitting 15 bad turns MUST still count as 1 distinct session (< 10) -> hold!
        for turn in range(15):
            store.insert_telemetry_event(
                trace_id=f"single-sess-turn-{turn}",
                session_id="chatty-single-session",
                policy_version="v2",
                bucket="canary",
                route_source="sidecar_routed",
                selected_model="deepseek-flash",
                misroute_suspected=(turn < 6),
                fallback_triggered=False,
                execution_cost_usd=0.20,
                classifier_cost_usd=0.001,
                cache_hit_ratio=0.10,
                e2e_latency_ms=2500.0,
                clef_error=(turn < 3),
                created_at=20.0 + turn,
            )
        res = ctrl.evaluate_and_transition(now_ts=15 * 3600)
        assert res.action == "hold"
        assert res.canary_metrics is not None
        assert res.canary_metrics.sessions == 1
        assert res.canary_metrics.avail_sessions == 1

        # Add 9 more distinct sessions (3 misrouted, 6 clean) -> 10 distinct sessions total,
        # 4 anomalous sessions (40% > 5%) -> MUST now trip quality redline.
        _seed_bucket(
            store,
            "canary",
            n=9,
            misroutes=3,
            cost=0.04,
            cache_hit=0.85,
            e2e_latency_ms=100.0,
            created_at=50.0,
            session_prefix="other-sess",
        )
        res2 = ctrl.evaluate_and_transition(now_ts=16 * 3600)
        assert res2.action == "rollback_and_block"
        assert res2.canary_metrics is not None
        assert res2.canary_metrics.sessions == 10
        assert res2.canary_metrics.anomalies == 4
    finally:
        store.close()


def test_quality_misroute_redline_small_and_large_sample_thresholds_and_min_anomalies(
    tmp_path: Path,
) -> None:
    # 1. Even with +10pp misroute delta (2/20 vs 0/20) and +11.1% effective cost (< +15%),
    #    anomalies=2 < cb_min_anomalies(3) MUST hold.
    store1, ctrl1 = _make_rollout_env(tmp_path / "m1", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store1, "stable", n=20, misroutes=0, cost=0.05, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store1, "canary", n=20, misroutes=2, cost=0.05, cache_hit=0.80, created_at=20.0)
        assert ctrl1.evaluate_and_transition(now_ts=1000.0).action == "hold"
    finally:
        store1.close()

    # 2. At n=25 (< 30), misroutes=3 (12%) vs stable 4/50 (8%) -> delta +4pp <= +5pp -> hold.
    #    Wait: cost effective = 25*0.05/22 = 0.0568 vs 50*0.05/46 = 0.0543 (+4.6% < +15%) -> hold.
    store2, ctrl2 = _make_rollout_env(tmp_path / "m2", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store2, "stable", n=50, misroutes=4, cost=0.05, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store2, "canary", n=25, misroutes=3, cost=0.05, cache_hit=0.80, created_at=20.0)
        assert ctrl2.evaluate_and_transition(now_ts=1000.0).action == "hold"
    finally:
        store2.close()

    # 3. At n=30 (>= 30), misroutes=3 (10%) vs stable 3/50 (6%) -> delta +4pp > +3pp -> rollback_and_block!
    store3, ctrl3 = _make_rollout_env(tmp_path / "m3", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store3, "stable", n=50, misroutes=3, cost=0.05, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store3, "canary", n=30, misroutes=3, cost=0.05, cache_hit=0.80, created_at=20.0)
        res3 = ctrl3.evaluate_and_transition(now_ts=1000.0)
        assert res3.action == "rollback_and_block"
        assert "quality" in res3.reason
    finally:
        store3.close()

    # 4. At n=12 (< 30), misroutes=3 (25%) vs stable 1/20 (5%) -> delta +20pp > +5pp and >=3 anomalies -> rollback!
    store4, ctrl4 = _make_rollout_env(tmp_path / "m4", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store4, "stable", n=20, misroutes=1, cost=0.05, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store4, "canary", n=12, misroutes=3, cost=0.05, cache_hit=0.80, created_at=20.0)
        res4 = ctrl4.evaluate_and_transition(now_ts=1000.0)
        assert res4.action == "rollback_and_block"
        assert "quality" in res4.reason
    finally:
        store4.close()


def test_cost_and_cache_synergy_boundaries_and_classifier_cost_inclusion(
    tmp_path: Path,
) -> None:
    # 1. Cache drop -14pp WITHOUT cost increase (cheap model saves money overall) -> MUST NOT trip.
    store1, ctrl1 = _make_rollout_env(tmp_path / "c1", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store1, "stable", n=20, misroutes=0, cost=0.06, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store1, "canary", n=12, misroutes=0, cost=0.02, cache_hit=0.66, created_at=20.0)
        assert ctrl1.evaluate_and_transition(now_ts=1000.0).action == "hold"
    finally:
        store1.close()

    # 2. Exact -10pp cache drop (0.80 vs 0.70, IEEE-754 0.80 - 0.70 == 0.10000000000000009)
    #    with slight cost increase (+2% < +15%) must NOT false-trip.
    store2, ctrl2 = _make_rollout_env(tmp_path / "c2", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store2, "stable", n=20, misroutes=0, cost=0.05, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store2, "canary", n=12, misroutes=0, cost=0.051, cache_hit=0.70, created_at=20.0)
        assert ctrl2.evaluate_and_transition(now_ts=1000.0).action == "hold"
    finally:
        store2.close()

    # 3. >15% effective cost increase driven by classifier_cost_usd -> MUST trip even with high cache_hit!
    store3, ctrl3 = _make_rollout_env(tmp_path / "c3", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(
            store3,
            "stable",
            n=20,
            misroutes=0,
            cost=0.04,
            classifier_cost=0.0002,
            cache_hit=0.80,
            created_at=10.0,
        )
        _seed_bucket(
            store3,
            "canary",
            n=10,
            misroutes=0,
            cost=0.04,
            classifier_cost=0.0100,
            cache_hit=0.85,
            created_at=20.0,
        )
        res3 = ctrl3.evaluate_and_transition(now_ts=1000.0)
        assert res3.action == "rollback_and_block"
        assert "cost" in res3.reason
    finally:
        store3.close()

    # 4. All canary sessions misrouted (non_misrouted == 0) safely falls back to mean total cost.
    store4, ctrl4 = _make_rollout_env(tmp_path / "c4", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store4, "stable", n=10, misroutes=0, cost=0.05, cache_hit=0.80, created_at=10.0)
        _seed_bucket(store4, "canary", n=10, misroutes=10, cost=0.05, cache_hit=0.80, created_at=20.0)
        res4 = ctrl4.evaluate_and_transition(now_ts=1000.0)
        assert res4.action == "rollback_and_block"
        assert res4.canary_metrics is not None
        assert res4.canary_metrics.effective_cost_usd == pytest.approx(0.05)
    finally:
        store4.close()


def test_route_source_filtering_and_availability_error_rate_redline(tmp_path: Path) -> None:
    # 1. manual_override must be ignored completely; sidecar_fallback excluded from quality/cost
    #    and counted into availability error rate (> 2% with >= 2 errors).
    store1, ctrl1 = _make_rollout_env(tmp_path / "a1", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store1, "stable", n=20, misroutes=0, cost=0.05, cache_hit=0.80, created_at=10.0)
        # 10 clean sidecar_routed canary sessions + 10 terrible manual_override sessions -> MUST hold!
        _seed_bucket(
            store1,
            "canary",
            n=10,
            misroutes=0,
            cost=0.04,
            cache_hit=0.85,
            route_source="sidecar_routed",
            created_at=20.0,
            session_prefix="clean-routed",
        )
        _seed_bucket(
            store1,
            "canary",
            n=10,
            misroutes=10,
            cost=5.00,
            cache_hit=0.0,
            route_source="manual_override",
            errors=10,
            e2e_latency_ms=5000.0,
            created_at=30.0,
            session_prefix="bad-manual",
        )
        res_manual = ctrl1.evaluate_and_transition(now_ts=1000.0)
        assert res_manual.action == "hold"
        assert res_manual.canary_metrics is not None
        assert res_manual.canary_metrics.sessions == 10
        assert res_manual.canary_metrics.anomalies == 0
        assert res_manual.canary_metrics.error_count == 0

        # Now add 2 sidecar_fallback events -> error_count=2, avail_sessions=12, rate=2/12=16.7% > 2% -> rollback!
        _seed_bucket(
            store1,
            "canary",
            n=2,
            misroutes=2,
            cost=2.0,
            cache_hit=0.10,
            route_source="sidecar_fallback",
            created_at=40.0,
            session_prefix="fallback-err",
        )
        res_fb = ctrl1.evaluate_and_transition(now_ts=2000.0)
        assert res_fb.action == "rollback_and_block"
        assert "availability" in res_fb.reason
        assert res_fb.canary_metrics is not None
        # Quality/cost sessions remained 10 (sidecar_fallback excluded from quality/cost)
        assert res_fb.canary_metrics.sessions == 10
        assert res_fb.canary_metrics.avail_sessions == 12
        assert res_fb.canary_metrics.error_count == 2
    finally:
        store1.close()

    # 2. Exact boundary: 2 errors out of 100 sessions (2.0% <= 2.0%) holds; 3/100 (3.0% > 2%) trips!
    store2, ctrl2 = _make_rollout_env(tmp_path / "a2", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(store2, "canary", n=98, errors=0, cost=0.04, created_at=10.0, session_prefix="ok")
        _seed_bucket(
            store2,
            "canary",
            n=2,
            errors=2,
            clef_error=True,
            cost=0.04,
            created_at=20.0,
            session_prefix="err2",
        )
        assert ctrl2.evaluate_and_transition(now_ts=1000.0).action == "hold"

        _seed_bucket(
            store2,
            "canary",
            n=1,
            errors=1,
            control_plane_error=True,
            cost=0.04,
            created_at=30.0,
            session_prefix="err3",
        )
        res2 = ctrl2.evaluate_and_transition(now_ts=2000.0)
        assert res2.action == "rollback_and_block"
        assert "availability" in res2.reason
    finally:
        store2.close()


def test_p95_latency_redline_uses_routing_decisions_only_and_ignores_llm_e2e_latency(
    tmp_path: Path,
) -> None:
    # 1. When routing_decisions has canary rows, P95 uses clef_latency_ms + local_latency_ms
    #    (ignoring slow LLM e2e_latency_ms=5000ms, and tripping if routing_decisions P95 > 1200ms).
    store1, ctrl1 = _make_rollout_env(tmp_path / "l1", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(
            store1,
            "canary",
            n=20,
            cost=0.04,
            e2e_latency_ms=5000.0,
            created_at=20.0,
        )
        for i in range(20):
            store1.insert_routing_decision(
                trace_id=f"rd-fast-{i}",
                session_id=f"rd-sess-{i}",
                rollout_id="rollout-v1",
                policy_version="v2",
                bucket="canary",
                selected_model="deepseek-flash",
                thinking=None,
                decision_reason="min_expected_loss",
                clef_called=True,
                clef_probs={},
                classifier_cost_usd=0.0002,
                clef_latency_ms=200.0,
                local_latency_ms=5.0,
                created_at=20.0 + i,
            )
        hold_res = ctrl1.evaluate_and_transition(now_ts=1000.0)
        assert hold_res.action == "hold"
        assert hold_res.canary_metrics is not None
        assert hold_res.canary_metrics.p95_latency_ms == pytest.approx(205.0)

        # Add 2 slow routing_decisions pushing P95 above 1200ms -> rollback!
        for j in range(2):
            store1.insert_routing_decision(
                trace_id=f"rd-slow-{j}",
                session_id=f"rd-slow-sess-{j}",
                rollout_id="rollout-v1",
                policy_version="v2",
                bucket="canary",
                selected_model="deepseek-flash",
                thinking=None,
                decision_reason="min_expected_loss",
                clef_called=True,
                clef_probs={},
                classifier_cost_usd=0.0002,
                clef_latency_ms=1300.0,
                local_latency_ms=20.0,
                created_at=50.0 + j,
            )
        trip_res = ctrl1.evaluate_and_transition(now_ts=2000.0)
        assert trip_res.action == "rollback_and_block"
        assert "latency" in trip_res.reason
    finally:
        store1.close()

    # 2. Negative test: even with NO routing_decisions rows, slow LLM-turn e2e_latency_ms=5000ms
    #    in telemetry_events MUST NEVER trip the 1200ms control-plane P95 breaker!
    store2, ctrl2 = _make_rollout_env(tmp_path / "l2", stable="v1", canary="v2", started_at=0.0)
    try:
        _seed_bucket(
            store2,
            "canary",
            n=10,
            cost=0.04,
            e2e_latency_ms=5000.0,
            created_at=20.0,
        )
        res2 = ctrl2.evaluate_and_transition(now_ts=1000.0)
        assert res2.action == "hold"
        assert res2.canary_metrics is not None
        assert res2.canary_metrics.p95_latency_ms is None
    finally:
        store2.close()

    # 3. Optional dedicated extra_json["control_plane_latency_ms"] > 1200ms DOES trip when routing_decisions is absent.
    store3, ctrl3 = _make_rollout_env(tmp_path / "l3", stable="v1", canary="v2", started_at=0.0)
    try:
        for i in range(10):
            store3.insert_telemetry_event(
                trace_id=f"cp-extra-{i}",
                session_id=f"cp-extra-sess-{i}",
                policy_version="v2",
                bucket="canary",
                route_source="sidecar_routed",
                selected_model="deepseek-flash",
                execution_cost_usd=0.04,
                e2e_latency_ms=5000.0,
                extra={"control_plane_latency_ms": 1350.0},
                created_at=20.0 + i,
            )
        res3 = ctrl3.evaluate_and_transition(now_ts=1000.0)
        assert res3.action == "rollback_and_block"
        assert "latency" in res3.reason
    finally:
        store3.close()


def test_atomic_rollback_and_persistence_across_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "persist.sqlite"
    store = SQLiteStore(db_path)
    store.set_active_state(
        rollout_id="rollout-v1",
        stable_version="v1",
        canary_version=None,
        canary_ratio=0.0,
        stage="stable",
        stage_started_at=0.0,
        updated_at=0.0,
    )
    ctrl = RolloutController(store)
    ctrl.register_candidate("v2", bundle_sha256="sha-v2-immutable", now_ts=10.0)
    _seed_bucket(store, "stable", n=20, misroutes=0, cost=0.05, cache_hit=0.80, created_at=20.0)
    _seed_bucket(store, "canary", n=10, misroutes=4, cost=0.05, cache_hit=0.80, created_at=30.0)

    # Simulate failure in block_version mid-transaction -> rollout_state MUST NOT partially mutate!
    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("disk_io_simulated_failure")

    monkeypatch.setattr(store, "block_version", _boom)
    with pytest.raises(RuntimeError, match="disk_io_simulated_failure"):
        ctrl.evaluate_and_transition(now_ts=100.0)

    mid_state = store.get_active_state()
    assert mid_state is not None
    assert mid_state.canary_version == "v2"
    assert mid_state.stage == "canary_20"
    assert store.list_blocked_versions() == []

    # Restore block_version and run rollback cleanly, then reopen DB from disk.
    monkeypatch.undo()
    res = ctrl.evaluate_and_transition(now_ts=200.0)
    assert res.action == "rollback_and_block"
    store.close()

    reopened = SQLiteStore(db_path)
    try:
        reopened_ctrl = RolloutController(reopened)
        assert reopened.is_version_blocked("v2", "sha-v2-immutable") is True
        with pytest.raises(ValueError, match="blocked"):
            reopened_ctrl.register_candidate("v2-clone", bundle_sha256="sha-v2-immutable")
    finally:
        reopened.close()

    # Legacy DB without candidate_registry opens cleanly and migrates schema automatically.
    legacy_db = tmp_path / "legacy_pre_p5.sqlite"
    with contextlib.closing(sqlite3.connect(legacy_db)) as legacy_conn:
        legacy_conn.executescript(
            """
            CREATE TABLE rollout_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                rollout_id TEXT NOT NULL,
                stable_version TEXT NOT NULL,
                canary_version TEXT,
                canary_ratio REAL NOT NULL DEFAULT 0.0,
                stage TEXT NOT NULL DEFAULT 'stable',
                stage_started_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            INSERT INTO rollout_state VALUES (1, 'r-legacy', 'v1', NULL, 0.0, 'stable', 0.0, 0.0);
            """
        )
        legacy_conn.commit()
    migrated = SQLiteStore(legacy_db)
    try:
        m_ctrl = RolloutController(migrated)
        m_ctrl.register_candidate("v2", bundle_sha256="sha-v2-legacy", now_ts=5.0)
        assert migrated.get_candidate_bundle_sha256("v2") == "sha-v2-legacy"
    finally:
        migrated.close()


# ---- FastAPI integration helpers ----

_SAMPLE_CONFIG_YAML = """
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${DEEPSEEK_TOKEN}
  llm_type: openai_completion
  max_output_tokens: 393216
- llm_model: claude-opus-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: ${CLAUDE_TOKEN}
  llm_type: anthropic_message
- llm_model: gpt-6.2-sol
  llm_base_url: https://sudocode.run
  llm_auth_token: ${GPT_TOKEN}
  llm_type: openai_completion
- llm_model: clef
  llm_base_url: ${CLOUDFLARE_AI_URL}
  llm_auth_token: ${CLOUDFLARE_TOKEN}
  llm_type: openai_response
"""


class _StubJevClient:
    cost_per_call_usd = 0.0002
    redact_enabled = True

    async def classify_once(
        self, packet_text: str, questions: list[QuestionSpec], *, allow_candidate_batch: bool = False
    ) -> DecisionResult:
        probs = {q.id: {"yes": 0.05, "no": 0.90, "unclear": 0.05} for q in questions}
        return DecisionResult(
            probabilities=probs,
            latency_ms=1.0,
            classifier_cost_usd=self.cost_per_call_usd,
            raw_question_count=len(questions),
        )


def _build_bundle(bundle_dir: Path, policy_version: str) -> str:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    questions = [
        QuestionSpec(id=f"q{i + 1}", prompt=f"Q{i + 1}?", options=["yes", "no", "unclear"])
        for i in range(6)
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
    X = rng.uniform(0.0, 0.3, size=(12, 18))
    X[:6, 0] = 0.85
    y = np.array([1] * 6 + [0] * 6, dtype=int)
    tree = DecisionTreeClassifier(max_depth=1, random_state=7).fit(X, y)
    leaf_posteriors = {
        int(lid): np.array([0.95, 0.95, 0.95], dtype=np.float64)
        for lid in np.unique(tree.apply(X))
    }
    model_path = bundle_dir / "model.joblib"
    joblib.dump(
        {
            "family": "sparse_tree_1_2",
            "estimator": tree,
            "leaf_posteriors": leaf_posteriors,
            "priors": np.array([0.95, 0.70, 0.85], dtype=np.float64),
        },
        model_path,
        compress=0,
    )
    pricing = {
        "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
        "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0, "cache_write": 6.25},
        "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0},
    }
    policy_doc: dict[str, Any] = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "active_actions": ["claude-opus-5-5|max", "deepseek-flash|null", "gpt-6.2-sol|null"],
        "critical_question_ids": ["q1"],
        "proxy_penalties": {},
        "alias_table": {},
        "classifier_cost_usd": 0.0002,
        "offline_rework_cost_usd": 10.0,
        "cache_control_config": {},
        "pricing_table": pricing,
        "questions_sha256": q_sha,
    }
    bundle_sha = compute_bundle_sha256(policy_doc, q_sha, model_path.read_bytes())
    policy_doc["bundle_sha256"] = bundle_sha
    (bundle_dir / "routing_policy.json").write_text(json.dumps(policy_doc), encoding="utf-8")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "policy_version": policy_version,
                "bundle_sha256": bundle_sha,
                "questions_sha256": q_sha,
            }
        ),
        encoding="utf-8",
    )
    return bundle_sha


@contextlib.asynccontextmanager
async def _asgi_client(app: Any) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:18790"
        ) as client:
            yield client


def _make_api_app(tmp_path: Path, *, auto_evaluate_rollout: bool = True) -> tuple[Any, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_SAMPLE_CONFIG_YAML, encoding="utf-8")
    cfg: LoadedConfig = load_config(
        cfg_path,
        env={
            "DEEPSEEK_TOKEN": "ds",
            "CLAUDE_TOKEN": "cl",
            "GPT_TOKEN": "gp",
            "CLOUDFLARE_TOKEN": "cf",
            "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
        },
    )
    reg_dir = tmp_path / "registry"
    _build_bundle(reg_dir / "v1", "v1")
    v2_sha = _build_bundle(reg_dir / "v2", "v2")
    app = create_app(
        cfg,
        reg_dir,
        tmp_path / "api.sqlite",
        jev_client=_StubJevClient(),  # type: ignore[arg-type]
        auto_evaluate_rollout=auto_evaluate_rollout,
    )
    return app, v2_sha


@pytest.mark.asyncio
async def test_fastapi_telemetry_hook_triggers_rollback_and_status_exposure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, v2_sha = _make_api_app(tmp_path, auto_evaluate_rollout=True)
    ctrl: RolloutController = app.state.rollout_controller
    ctrl.register_candidate("v2", bundle_sha256=v2_sha, now_ts=100.0)

    async with _asgi_client(app) as client:
        for i in range(10):
            resp = await client.post(
                "/v1/telemetry",
                json={
                    "trace_id": f"api-tel-{i}",
                    "session_id": f"api-sess-{i}",
                    "policy_version": "v2",
                    "bucket": "canary",
                    "route_source": "sidecar_routed",
                    "selected_model": "deepseek-flash",
                    "misroute_suspected": (i < 4),
                    "execution_cost_usd": 0.04,
                    "classifier_cost_usd": 0.0002,
                    "cache_hit_ratio": 0.80,
                    "created_at": 110.0 + i,
                },
            )
            assert resp.status_code == 202

        status = await client.get("/v1/status")
        assert status.status_code == 200
        sd = status.json()
        assert sd["rollout"]["stable_version"] == "v1"
        assert sd["rollout"]["canary_version"] is None
        assert sd["rollout"]["stage"] == "stable"
        assert len(sd["blocked_versions"]) == 1
        assert sd["blocked_versions"][0]["version"] == "v2"
        assert sd["blocked_versions"][0]["bundle_sha256"] == v2_sha
        assert sd["last_rollout_transition"] is not None
        assert sd["last_rollout_transition"]["action"] == "rollback_and_block"
        assert "quality" in sd["last_rollout_transition"]["reason"]

    # Even if rollout evaluation raises unexpectedly, POST /v1/telemetry MUST still return 202.
    app2, v2_sha2 = _make_api_app(tmp_path / "err_hook", auto_evaluate_rollout=True)
    app2.state.rollout_controller.register_candidate("v2", bundle_sha256=v2_sha2, now_ts=100.0)

    def _broken_eval(*args: Any, **kwargs: Any) -> TransitionAction:
        raise RuntimeError("eval_boom")

    monkeypatch.setattr(app2.state.rollout_controller, "evaluate_and_transition", _broken_eval)
    async with _asgi_client(app2) as client2:
        r202 = await client2.post(
            "/v1/telemetry",
            json={
                "trace_id": "safe-202",
                "session_id": "safe-sess",
                "policy_version": "v2",
                "bucket": "canary",
                "route_source": "sidecar_routed",
                "selected_model": "deepseek-flash",
                "created_at": 120.0,
            },
        )
        assert r202.status_code == 202

    # auto_evaluate_rollout=False disables post-telemetry rollout transitions.
    app3, v2_sha3 = _make_api_app(tmp_path / "no_auto", auto_evaluate_rollout=False)
    app3.state.rollout_controller.register_candidate("v2", bundle_sha256=v2_sha3, now_ts=100.0)
    async with _asgi_client(app3) as client3:
        for i in range(10):
            r = await client3.post(
                "/v1/telemetry",
                json={
                    "trace_id": f"no-auto-{i}",
                    "session_id": f"no-auto-sess-{i}",
                    "policy_version": "v2",
                    "bucket": "canary",
                    "route_source": "sidecar_routed",
                    "selected_model": "deepseek-flash",
                    "misroute_suspected": True,
                    "created_at": 110.0 + i,
                },
            )
            assert r.status_code == 202
        st3 = await client3.get("/v1/status")
        assert st3.status_code == 200
        assert st3.json()["rollout"]["canary_version"] == "v2"
        assert st3.json()["last_rollout_transition"] is None


@pytest.mark.asyncio
async def test_real_plugin_sidecar_fallback_telemetry_attributed_via_assignments_and_hash(
    tmp_path: Path,
) -> None:
    # 1. End-to-end HTTP POST /v1/telemetry with real TS-plugin-shaped sidecar_fallback payloads
    #    (policy_version="fallback", bucket="stable" from SidecarClient, and bucket=None from index hydration).
    app, v2_sha = _make_api_app(tmp_path / "http_fb", auto_evaluate_rollout=True)
    store: SQLiteStore = app.state.store
    ctrl: RolloutController = app.state.rollout_controller
    ctrl.register_candidate("v2", bundle_sha256=v2_sha, now_ts=100.0)
    active_state = store.get_active_state()
    assert active_state is not None
    rollout_id = active_state.rollout_id

    canary_sids = [
        f"fb-cand-{i}"
        for i in range(100)
        if hash_to_unit_interval(rollout_id, f"fb-cand-{i}") < 0.20
    ]
    stable_sids = [
        f"fb-stab-{i}"
        for i in range(100)
        if hash_to_unit_interval(rollout_id, f"fb-stab-{i}") >= 0.20
    ]
    assert len(canary_sids) >= 3 and len(stable_sids) >= 2

    # Pre-bind one canary session in session_assignments (as /v1/route does on turn 1),
    # even using a session_id whose hash would not normally matter if ratio changed.
    bound_canary_sid = canary_sids[0]
    unbound_canary_sid = canary_sids[1]
    unbound_stable_sid = stable_sids[0]
    store.save_session_assignment(rollout_id, bound_canary_sid, "canary", "v2", assigned_at=105.0)

    async with _asgi_client(app) as client:
        # Seed 8 healthy sidecar_routed canary turns (total canary avail sessions will reach 10 with 2 fallbacks).
        for idx in range(8):
            r_ok = await client.post(
                "/v1/telemetry",
                json={
                    "trace_id": f"ok-can-{idx}",
                    "session_id": f"ok-can-sess-{idx}",
                    "policy_version": "v2",
                    "bucket": "canary",
                    "route_source": "sidecar_routed",
                    "selected_model": "deepseek-flash",
                    "execution_cost_usd": 0.04,
                    "classifier_cost_usd": 0.0002,
                    "cache_hit_ratio": 0.85,
                    "created_at": 110.0 + idx,
                },
            )
            assert r_ok.status_code == 202

        # A stable-hashed fallback payload with policy_version="fallback", bucket="stable" MUST stay stable.
        r_fb_stable = await client.post(
            "/v1/telemetry",
            json={
                "trace_id": "fb-stable-trace",
                "session_id": unbound_stable_sid,
                "policy_version": "fallback",
                "bucket": "stable",
                "route_source": "sidecar_fallback",
                "selected_model": "claude-opus-5-5",
                "thinking": "max",
                "fallback_triggered": True,
                "control_plane_error": True,
                "created_at": 120.0,
            },
        )
        assert r_fb_stable.status_code == 202
        assert store.get_active_state().canary_version == "v2"  # type: ignore[union-attr]

        # Bound canary session hits SidecarClient fallback: policy_version="fallback", bucket="stable" (1 error -> hold).
        r_fb_c1 = await client.post(
            "/v1/telemetry",
            json={
                "trace_id": "fb-can-trace-1",
                "session_id": bound_canary_sid,
                "policy_version": "fallback",
                "bucket": "stable",
                "route_source": "sidecar_fallback",
                "selected_model": "claude-opus-5-5",
                "thinking": "max",
                "fallback_triggered": True,
                "control_plane_error": True,
                "created_at": 121.0,
            },
        )
        assert r_fb_c1.status_code == 202
        assert store.get_active_state().canary_version == "v2"  # type: ignore[union-attr]

        # Unbound canary-hashed session hits hydrated fallback: policy_version="fallback", bucket=None -> 2nd canary error -> rollback!
        r_fb_c2 = await client.post(
            "/v1/telemetry",
            json={
                "trace_id": "fb-can-trace-2",
                "session_id": unbound_canary_sid,
                "policy_version": "fallback",
                "bucket": None,
                "route_source": "sidecar_fallback",
                "selected_model": "claude-opus-5-5",
                "thinking": "max",
                "fallback_triggered": True,
                "control_plane_error": True,
                "created_at": 122.0,
            },
        )
        assert r_fb_c2.status_code == 202

        st = await client.get("/v1/status")
        assert st.status_code == 200
        sd = st.json()
        assert sd["rollout"]["stable_version"] == "v1"
        assert sd["rollout"]["canary_version"] is None
        assert sd["last_rollout_transition"] is not None
        assert sd["last_rollout_transition"]["action"] == "rollback_and_block"
        assert "availability" in sd["last_rollout_transition"]["reason"]
        assert len(sd["blocked_versions"]) == 1
        assert sd["blocked_versions"][0]["version"] == "v2"

        with contextlib.closing(sqlite3.connect(tmp_path / "http_fb" / "api.sqlite")) as conn:
            fb_rows = dict(
                conn.execute(
                    "SELECT trace_id, bucket FROM telemetry_events WHERE trace_id LIKE 'fb-%'"
                ).fetchall()
            )
        assert fb_rows == {
            "fb-stable-trace": "stable",
            "fb-can-trace-1": "canary",
            "fb-can-trace-2": "canary",
        }

    # 2. Direct SQLiteStore insertion bypassing post_telemetry MUST also attribute fallback rows cleanly!
    store2, ctrl2 = _make_rollout_env(tmp_path / "direct_fb", stable="v1", canary="v2", started_at=0.0)
    try:
        st2 = store2.get_active_state()
        assert st2 is not None
        r2_id = st2.rollout_id
        cand_hash_sid = next(
            f"dir-cand-{i}"
            for i in range(100)
            if hash_to_unit_interval(r2_id, f"dir-cand-{i}") < 0.20
        )
        stab_hash_sid = next(
            f"dir-stab-{i}"
            for i in range(100)
            if hash_to_unit_interval(r2_id, f"dir-stab-{i}") >= 0.20
        )
        # Bind a session whose hash >= 0.20 directly to canary in session_assignments to test binding priority!
        store2.save_session_assignment(r2_id, stab_hash_sid, "canary", "v2", assigned_at=5.0)
        _seed_bucket(store2, "canary", n=8, cost=0.04, cache_hit=0.85, created_at=10.0)
        store2.insert_telemetry_event(
            trace_id="dir-fb-1",
            session_id=stab_hash_sid,
            policy_version="fallback",
            bucket="stable",
            route_source="sidecar_fallback",
            selected_model="claude-opus-5-5",
            fallback_triggered=True,
            control_plane_error=True,
            created_at=20.0,
        )
        store2.insert_telemetry_event(
            trace_id="dir-fb-2",
            session_id=cand_hash_sid,
            policy_version="fallback",
            bucket=None,
            route_source="sidecar_fallback",
            selected_model="claude-opus-5-5",
            fallback_triggered=True,
            control_plane_error=True,
            created_at=21.0,
        )
        res_dir = ctrl2.evaluate_and_transition(now_ts=100.0)
        assert res_dir.action == "rollback_and_block"
        assert "availability" in res_dir.reason
        assert res_dir.canary_metrics is not None
        assert res_dir.canary_metrics.avail_sessions == 10
        assert res_dir.canary_metrics.error_count == 2
    finally:
        store2.close()


@pytest.mark.asyncio
async def test_startup_cleans_blocked_sha_canary_and_bucketer_checks_sha(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_SAMPLE_CONFIG_YAML, encoding="utf-8")
    cfg = load_config(
        cfg_path,
        env={
            "DEEPSEEK_TOKEN": "ds",
            "CLAUDE_TOKEN": "cl",
            "GPT_TOKEN": "gp",
            "CLOUDFLARE_TOKEN": "cf",
            "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
        },
    )
    reg_dir = tmp_path / "registry"
    _build_bundle(reg_dir / "v1", "v1")
    retagged_sha = _build_bundle(reg_dir / "v_bad_retagged", "v_bad_retagged")

    db_path = tmp_path / "startup_blocked.sqlite"
    store = SQLiteStore(db_path)
    store.block_version("v_bad_orig", retagged_sha, reason="cache_collapse", blocked_at=50.0)
    store.set_active_state(
        ActiveRolloutState(
            rollout_id="rollout-blocked",
            stable_version="v1",
            canary_version="v_bad_retagged",
            canary_ratio=0.20,
            stage="canary_20",
            stage_started_at=60.0,
            updated_at=60.0,
        )
    )
    store.save_session_assignment(
        "rollout-blocked", "sticky-can-sess", "canary", "v_bad_retagged", assigned_at=61.0
    )
    store.save_candidate_bundle("v_bad_retagged", retagged_sha, registered_at=60.0)

    # assign_bucket must NOT assign canary when canary's registered SHA is blocked under another version
    b_sticky, v_sticky = assign_bucket(
        store,
        session_id="sticky-can-sess",
        rollout_id="rollout-blocked",
        stable_version="v1",
        canary_version="v_bad_retagged",
        canary_ratio=1.0,
    )
    assert (b_sticky, v_sticky) == ("stable", "v1")

    b_new, v_new = assign_bucket(
        store,
        session_id="fresh-can-sess",
        rollout_id="rollout-blocked",
        stable_version="v1",
        canary_version="v_bad_retagged",
        canary_ratio=1.0,
    )
    assert (b_new, v_new) == ("stable", "v1")
    store.close()

    # Startup create_app must reset rollout_state cleanly back to stable!
    app = create_app(
        cfg,
        reg_dir,
        db_path,
        jev_client=_StubJevClient(),  # type: ignore[arg-type]
        auto_evaluate_rollout=False,
    )
    async with _asgi_client(app) as client:
        st = await client.get("/v1/status")
        assert st.status_code == 200
        sd = st.json()
        assert sd["rollout"]["stable_version"] == "v1"
        assert sd["rollout"]["canary_version"] is None
        assert sd["rollout"]["canary_ratio"] == 0.0
        assert sd["rollout"]["stage"] == "stable"
    reopened = SQLiteStore(db_path)
    try:
        persisted = reopened.get_active_state()
        assert persisted is not None
        assert persisted.canary_version is None
        assert persisted.stage == "stable"
    finally:
        reopened.close()


def test_register_candidate_idempotent_in_canary_50_and_forbids_sha_mutation(tmp_path: Path) -> None:
    store, ctrl = _make_rollout_env(
        tmp_path, stable="v1", canary="v2", ratio=0.50, started_at=500.0, canary_sha="sha-v2"
    )
    try:
        before = store.get_active_state()
        assert before is not None
        assert before.stage == "canary_50"
        assert before.canary_ratio == pytest.approx(0.50)
        assert before.stage_started_at == pytest.approx(500.0)

        # Duplicate register_candidate with same SHA on canary_50 must be an idempotent no-op!
        ctrl.register_candidate("v2", bundle_sha256="sha-v2", now_ts=900.0)
        after = store.get_active_state()
        assert after == before

        # Different SHA for an already-registered version must raise ValueError!
        with pytest.raises(ValueError, match="immutable|bundle_sha256"):
            ctrl.register_candidate("v2", bundle_sha256="sha-v2-mutated", now_ts=950.0)
        assert store.get_candidate_bundle_sha256("v2") == "sha-v2"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_delayed_telemetry_never_regresses_timestamps_and_periodic_eval_offloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Direct controller rollback with now_ts < stage_started_at preserves monotonic timestamps.
    store, ctrl = _make_rollout_env(
        tmp_path / "direct_mono", stable="v1", canary="v2", ratio=0.20, started_at=1000.0
    )
    try:
        _seed_bucket(store, "stable", n=10, misroutes=0, cost=0.05, cache_hit=0.80, created_at=1005.0)
        _seed_bucket(store, "canary", n=10, misroutes=4, cost=0.05, cache_hit=0.80, created_at=1006.0)
        tx = ctrl.evaluate_and_transition(now_ts=500.0)
        assert tx.action == "rollback_and_block"
        st = store.get_active_state()
        assert st is not None
        assert st.stage_started_at >= 1000.0
        assert st.updated_at >= 1000.0
        blocked = store.list_blocked_versions()
        assert len(blocked) == 1
        assert blocked[0]["blocked_at"] >= 1000.0
    finally:
        store.close()

    # 2. FastAPI POST /v1/telemetry with delayed created_at < stage_started_at triggers monotonic rollback.
    app, v2_sha = _make_api_app(tmp_path / "api_mono", auto_evaluate_rollout=True)
    app_store: SQLiteStore = app.state.store
    app.state.rollout_controller.register_candidate("v2", bundle_sha256=v2_sha, now_ts=1000.0)
    _seed_bucket(app_store, "stable", n=10, misroutes=0, cost=0.05, cache_hit=0.80, created_at=1005.0)
    _seed_bucket(app_store, "canary", n=10, misroutes=4, cost=0.05, cache_hit=0.80, created_at=1006.0)

    async with _asgi_client(app) as client:
        resp = await client.post(
            "/v1/telemetry",
            json={
                "trace_id": "delayed-tr",
                "session_id": "delayed-sess",
                "policy_version": "v1",
                "bucket": "stable",
                "route_source": "sidecar_routed",
                "selected_model": "claude-opus-5-5",
                "created_at": 400.0,
            },
        )
        assert resp.status_code == 202
        st_post = app_store.get_active_state()
        assert st_post is not None
        assert st_post.canary_version is None
        assert st_post.stage_started_at >= 1000.0
        assert st_post.updated_at >= 1000.0
        assert app_store.list_blocked_versions()[0]["blocked_at"] >= 1000.0

    # 3. _periodic_rollout_eval must execute in a worker thread (not on the asyncio event-loop thread).
    cfg_path = tmp_path / "cfg_periodic.yaml"
    cfg_path.write_text(_SAMPLE_CONFIG_YAML, encoding="utf-8")
    cfg = load_config(
        cfg_path,
        env={
            "DEEPSEEK_TOKEN": "ds",
            "CLAUDE_TOKEN": "cl",
            "GPT_TOKEN": "gp",
            "CLOUDFLARE_TOKEN": "cf",
            "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
        },
    )
    reg_dir = tmp_path / "reg_periodic"
    _build_bundle(reg_dir / "v1", "v1")
    v2_p_sha = _build_bundle(reg_dir / "v2", "v2")
    app_p = create_app(
        cfg,
        reg_dir,
        tmp_path / "periodic.sqlite",
        jev_client=_StubJevClient(),  # type: ignore[arg-type]
        auto_evaluate_rollout=True,
        rollout_eval_interval_sec=0.02,
    )
    app_p.state.rollout_controller.register_candidate("v2", bundle_sha256=v2_p_sha, now_ts=10.0)
    main_tid = threading.get_ident()
    eval_tids: list[int] = []
    orig_eval = app_p.state.rollout_controller.evaluate_and_transition

    def _spy_eval(*args: Any, **kwargs: Any) -> TransitionAction:
        eval_tids.append(threading.get_ident())
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(app_p.state.rollout_controller, "evaluate_and_transition", _spy_eval)
    async with _asgi_client(app_p):
        for _ in range(25):
            if eval_tids:
                break
            await asyncio.sleep(0.02)
    assert eval_tids
    assert all(tid != main_tid for tid in eval_tids)
