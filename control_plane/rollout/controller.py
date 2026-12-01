"""Single-user adaptive canary rollout state machine and robust circuit-breaker."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from control_plane.rollout.bucketer import hash_to_unit_interval
from control_plane.storage.db import ActiveRolloutState, BucketName, SQLiteStore

TransitionActionType = Literal[
    "hold",
    "promote_to_50",
    "promote_to_stable",
    "rollback_and_block",
]

_RATE_EPS = 1e-9
_COST_EPS = 1e-12
_MIN_AVAIL_ERRORS = 2


@dataclass(frozen=True)
class RolloutThresholds:
    """Configurable thresholds for single-user canary promotion and circuit breaking."""

    canary20_min_sessions: int = 10
    canary20_min_hours: float = 12.0
    canary50_min_sessions: int = 20
    canary50_min_hours: float = 24.0
    cb_min_sessions: int = 10
    cb_min_anomalies: int = 3
    cb_misroute_delta_small: float = 0.05
    cb_misroute_delta_30: float = 0.03
    cb_cost_increase_ratio: float = 0.15
    cb_cache_drop_pp: float = 0.10
    cb_error_rate: float = 0.02
    cb_p95_ms: float = 1200.0

    def __post_init__(self) -> None:
        for int_name in (
            "canary20_min_sessions",
            "canary50_min_sessions",
            "cb_min_sessions",
            "cb_min_anomalies",
        ):
            if getattr(self, int_name) < 1:
                raise ValueError(f"{int_name} must be >= 1, got {getattr(self, int_name)!r}")
        for float_name in (
            "canary20_min_hours",
            "canary50_min_hours",
            "cb_misroute_delta_small",
            "cb_misroute_delta_30",
            "cb_cost_increase_ratio",
            "cb_cache_drop_pp",
            "cb_error_rate",
            "cb_p95_ms",
        ):
            val = getattr(self, float_name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{float_name} must be finite and >= 0.0, got {val!r}")


@dataclass(frozen=True)
class BucketMetrics:
    """Stage-windowed per-bucket health, quality, cost, cache, and latency summary."""

    sessions: int
    avail_sessions: int
    events: int
    avail_events: int
    anomalies: int
    misroute_rate: float
    effective_cost_usd: float
    cache_hit_ratio: float | None
    error_count: int
    error_rate: float
    p95_latency_ms: float | None


@dataclass(frozen=True)
class TransitionAction:
    """Outcome of one rollout evaluation cycle."""

    action: TransitionActionType
    reason: str
    rollout_id: str | None
    stable_version: str
    canary_version: str | None
    stage: str
    canary_ratio: float
    evaluated_at: float
    canary_metrics: BucketMetrics | None = None
    stable_metrics: BucketMetrics | None = None


def _percentile(values: Sequence[float], q: float) -> float | None:
    """Compute linear-interpolated quantile matching numpy.percentile."""
    n = len(values)
    if n == 0:
        return None
    ordered = sorted(float(v) for v in values)
    if n == 1:
        return ordered[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def resolve_fallback_bucket(
    store: SQLiteStore,
    state: ActiveRolloutState,
    session_id: str,
) -> BucketName:
    """Resolve bucket for unattributed ``sidecar_fallback`` events via sticky binding or hash."""
    existing = store.get_session_assignment(state.rollout_id, session_id)
    if existing is not None:
        if (
            existing.bucket == "canary"
            and state.canary_version is not None
            and state.canary_ratio > 0.0
            and existing.policy_version == state.canary_version
        ):
            return "canary"
        return "stable"
    if (
        state.canary_version is not None
        and state.canary_ratio > 0.0
        and hash_to_unit_interval(state.rollout_id, session_id) < state.canary_ratio
    ):
        return "canary"
    return "stable"


def _attribute_telemetry_row(
    store: SQLiteStore,
    state: ActiveRolloutState,
    row: Mapping[str, Any],
) -> BucketName | None:
    src = str(row["route_source"])
    if src == "manual_override":
        return None
    bucket = row["bucket"]
    pv = row["policy_version"]

    if src == "sidecar_fallback" and pv in (None, "fallback"):
        if bucket == "canary":
            return "canary" if state.canary_version is not None else None
        if bucket in (None, "stable"):
            return resolve_fallback_bucket(store, state, str(row["session_id"]))
        return None

    if (bucket == "canary" and pv in (None, state.canary_version)) or (
        bucket is None and state.canary_version is not None and pv == state.canary_version
    ):
        return "canary" if state.canary_version is not None else None

    if (bucket == "stable" and pv in (None, state.stable_version)) or (
        bucket is None and pv == state.stable_version
    ):
        return "stable"

    return None


def _extract_control_plane_extra_latencies(avail_rows: Sequence[Mapping[str, Any]]) -> list[float]:
    latencies: list[float] = []
    for row in avail_rows:
        extra_raw = row.get("extra_json")
        if not extra_raw:
            continue
        try:
            extra_obj = json.loads(str(extra_raw))
        except (ValueError, TypeError):
            continue
        if isinstance(extra_obj, Mapping):
            val = extra_obj.get("control_plane_latency_ms")
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
            ):
                latencies.append(float(val))
    return latencies


def _compute_bucket_metrics(
    store: SQLiteStore,
    *,
    bucket: BucketName,
    policy_version: str | None,
    since_ts: float,
    rows: Sequence[Mapping[str, Any]] | None = None,
) -> BucketMetrics:
    raw_rows = (
        list(rows)
        if rows is not None
        else store.get_bucket_telemetry_since(
            bucket=bucket,
            policy_version=policy_version,
            since_ts=since_ts,
        )
    )
    avail_rows = [r for r in raw_rows if r["route_source"] != "manual_override"]
    qual_rows = [r for r in avail_rows if r["route_source"] != "sidecar_fallback"]

    by_session: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in qual_rows:
        by_session[str(row["session_id"])].append(row)

    sessions = len(by_session)
    anomalies = 0
    total_session_cost = 0.0
    session_caches: list[float] = []

    for s_rows in by_session.values():
        had_anomaly = any(
            bool(r["misroute_suspected"]) or bool(r["fallback_triggered"])
            for r in s_rows
        )
        if had_anomaly:
            anomalies += 1
        turn_costs = [
            float(r["execution_cost_usd"]) + float(r["classifier_cost_usd"])
            for r in s_rows
        ]
        total_session_cost += sum(turn_costs) / len(turn_costs)

        cache_vals = [
            float(r["cache_hit_ratio"])
            for r in s_rows
            if r["cache_hit_ratio"] is not None
        ]
        if cache_vals:
            session_caches.append(sum(cache_vals) / len(cache_vals))

    misroute_rate = (anomalies / sessions) if sessions > 0 else 0.0
    non_misrouted = sessions - anomalies
    if sessions == 0:
        effective_cost_usd = 0.0
    elif non_misrouted > 0:
        effective_cost_usd = total_session_cost / non_misrouted
    else:
        effective_cost_usd = total_session_cost / sessions

    cache_hit_ratio = (
        (sum(session_caches) / len(session_caches)) if session_caches else None
    )

    avail_sessions = len({str(r["session_id"]) for r in avail_rows})
    avail_events = len(avail_rows)
    error_count = sum(
        1
        for r in avail_rows
        if r["route_source"] == "sidecar_fallback"
        or bool(r["clef_error"])
        or bool(r["control_plane_error"])
    )
    error_rate = (error_count / avail_events) if avail_events > 0 else 0.0

    # Strictly use control-plane routing latency (never LLM-turn telemetry e2e_latency_ms).
    rd_latencies = store.get_bucket_routing_latencies_since(
        bucket=bucket,
        policy_version=policy_version,
        since_ts=since_ts,
    )
    if rd_latencies:
        p95_latency_ms = _percentile(rd_latencies, 95.0)
    else:
        cp_extra_latencies = _extract_control_plane_extra_latencies(avail_rows)
        p95_latency_ms = _percentile(cp_extra_latencies, 95.0)

    return BucketMetrics(
        sessions=sessions,
        avail_sessions=avail_sessions,
        events=len(qual_rows),
        avail_events=avail_events,
        anomalies=anomalies,
        misroute_rate=misroute_rate,
        effective_cost_usd=effective_cost_usd,
        cache_hit_ratio=cache_hit_ratio,
        error_count=error_count,
        error_rate=error_rate,
        p95_latency_ms=p95_latency_ms,
    )


class RolloutController:
    """Single-user staged canary promoter (20%->50%->100%) and robust circuit breaker."""

    def __init__(
        self,
        store: SQLiteStore,
        thresholds: RolloutThresholds = RolloutThresholds(),
    ) -> None:
        self.store = store
        self.thresholds = thresholds
        self._lock = threading.RLock()
        self._last_transition: TransitionAction | None = None

    @property
    def last_transition(self) -> TransitionAction | None:
        """Return the latest recorded rollout evaluation result, if any."""
        with self._lock:
            return self._last_transition

    def register_candidate(
        self,
        version: str,
        bundle_sha256: str,
        *,
        now_ts: float | None = None,
    ) -> None:
        """Register a validated candidate version and enter the canary_20 stage."""
        clean_version = version.strip()
        clean_sha = bundle_sha256.strip()
        if not clean_version:
            raise ValueError("Candidate version must be a non-empty string")
        if not clean_sha:
            raise ValueError("Candidate bundle_sha256 must be a non-empty string")

        ts = time.time() if now_ts is None else float(now_ts)
        with self._lock, self.store.transaction():
            if self.store.is_version_blocked(clean_version, clean_sha):
                raise ValueError(
                    f"Candidate version {clean_version!r} "
                    f"(bundle_sha256={clean_sha!r}) is blocked"
                )
            state = self.store.get_active_state()
            if state is None:
                raise ValueError(
                    "Cannot register candidate before active rollout state is initialized"
                )
            registered_sha = self.store.get_candidate_bundle_sha256(clean_version)
            if registered_sha is not None and registered_sha != clean_sha:
                raise ValueError(
                    f"Cannot mutate immutable bundle_sha256 for candidate {clean_version!r}: "
                    f"registered={registered_sha!r}, got={clean_sha!r}"
                )
            if state.stable_version == clean_version:
                raise ValueError(
                    f"Candidate {clean_version!r} is already the active stable_version"
                )
            if state.canary_version == clean_version:
                if registered_sha is None:
                    self.store.save_candidate_bundle(
                        clean_version, clean_sha, registered_at=ts
                    )
                return

            self.store.save_candidate_bundle(
                clean_version, clean_sha, registered_at=ts
            )
            rollout_id = f"rollout-{state.stable_version}-{clean_version}-{int(ts * 1000)}"
            self.store.set_active_state(
                ActiveRolloutState(
                    rollout_id=rollout_id,
                    stable_version=state.stable_version,
                    canary_version=clean_version,
                    canary_ratio=0.20,
                    stage="canary_20",
                    stage_started_at=ts,
                    updated_at=ts,
                )
            )

    def _detect_breaker_reasons(
        self,
        canary: BucketMetrics,
        stable: BucketMetrics,
    ) -> list[str]:
        t = self.thresholds
        reasons: list[str] = []

        if canary.sessions >= t.cb_min_sessions:
            if canary.anomalies >= t.cb_min_anomalies:
                delta = canary.misroute_rate - stable.misroute_rate
                if delta > t.cb_misroute_delta_small + _RATE_EPS:
                    reasons.append("circuit_breaker_quality_misroute_spike")
                elif canary.sessions >= 30 and delta > t.cb_misroute_delta_30 + _RATE_EPS:
                    reasons.append("circuit_breaker_quality_misroute_spike_30")

            if stable.effective_cost_usd > 0.0:
                if (
                    canary.effective_cost_usd
                    > stable.effective_cost_usd * (1.0 + t.cb_cost_increase_ratio)
                    + _COST_EPS
                ):
                    reasons.append("circuit_breaker_cost_spike")
                elif (
                    canary.cache_hit_ratio is not None
                    and stable.cache_hit_ratio is not None
                    and (stable.cache_hit_ratio - canary.cache_hit_ratio)
                    > t.cb_cache_drop_pp + _RATE_EPS
                    and canary.effective_cost_usd > stable.effective_cost_usd + _COST_EPS
                ):
                    reasons.append("circuit_breaker_cache_drop_and_cost_increase")

        if canary.avail_sessions >= t.cb_min_sessions:
            if (
                canary.error_count >= _MIN_AVAIL_ERRORS
                and canary.error_rate > t.cb_error_rate + _RATE_EPS
            ):
                reasons.append("circuit_breaker_availability_error_rate")
            if (
                canary.p95_latency_ms is not None
                and canary.p95_latency_ms > t.cb_p95_ms + _RATE_EPS
            ):
                reasons.append("circuit_breaker_p95_latency_spike")

        return reasons

    def evaluate_and_transition(
        self, now_ts: float | None = None
    ) -> TransitionAction:
        """Evaluate current stage metrics and execute promotion or atomic rollback+block."""
        ts = time.time() if now_ts is None else float(now_ts)
        with self._lock, self.store.transaction():
            state = self.store.get_active_state()
            if state is None:
                res = TransitionAction(
                    action="hold",
                    reason="no_active_state",
                    rollout_id=None,
                    stable_version="",
                    canary_version=None,
                    stage="uninitialized",
                    canary_ratio=0.0,
                    evaluated_at=ts,
                )
                self._last_transition = res
                return res

            if (
                state.canary_version is None
                or state.stage == "stable"
                or state.canary_ratio <= 0.0
            ):
                res = TransitionAction(
                    action="hold",
                    reason="no_active_canary",
                    rollout_id=state.rollout_id,
                    stable_version=state.stable_version,
                    canary_version=state.canary_version,
                    stage=state.stage,
                    canary_ratio=state.canary_ratio,
                    evaluated_at=ts,
                )
                self._last_transition = res
                return res

            canary_ver = state.canary_version
            canary_sha = self.store.get_candidate_bundle_sha256(canary_ver)

            if self.store.is_version_blocked(canary_ver, canary_sha):
                eff_ts = max(ts, float(state.stage_started_at), float(state.updated_at))
                self.store.set_active_state(
                    ActiveRolloutState(
                        rollout_id=state.rollout_id,
                        stable_version=state.stable_version,
                        canary_version=None,
                        canary_ratio=0.0,
                        stage="stable",
                        stage_started_at=eff_ts,
                        updated_at=eff_ts,
                    )
                )
                res = TransitionAction(
                    action="rollback_and_block",
                    reason="canary_version_already_blocked",
                    rollout_id=state.rollout_id,
                    stable_version=state.stable_version,
                    canary_version=None,
                    stage="stable",
                    canary_ratio=0.0,
                    evaluated_at=eff_ts,
                )
                self._last_transition = res
                return res

            stage_rows = self.store.get_telemetry_since(state.stage_started_at)
            canary_rows: list[dict[str, Any]] = []
            stable_rows: list[dict[str, Any]] = []
            for row in stage_rows:
                attributed = _attribute_telemetry_row(self.store, state, row)
                if attributed == "canary":
                    canary_rows.append(row)
                elif attributed == "stable":
                    stable_rows.append(row)

            canary_metrics = _compute_bucket_metrics(
                self.store,
                bucket="canary",
                policy_version=canary_ver,
                since_ts=state.stage_started_at,
                rows=canary_rows,
            )
            stable_metrics = _compute_bucket_metrics(
                self.store,
                bucket="stable",
                policy_version=state.stable_version,
                since_ts=state.stage_started_at,
                rows=stable_rows,
            )

            breaker_reasons = self._detect_breaker_reasons(
                canary_metrics, stable_metrics
            )
            if breaker_reasons:
                reason = ";".join(breaker_reasons)
                resolved_sha = canary_sha or f"unregistered:{canary_ver}"
                eff_ts = max(ts, float(state.stage_started_at), float(state.updated_at))
                self.store.set_active_state(
                    ActiveRolloutState(
                        rollout_id=state.rollout_id,
                        stable_version=state.stable_version,
                        canary_version=None,
                        canary_ratio=0.0,
                        stage="stable",
                        stage_started_at=eff_ts,
                        updated_at=eff_ts,
                    )
                )
                self.store.block_version(
                    canary_ver, resolved_sha, reason=reason, blocked_at=eff_ts
                )
                res = TransitionAction(
                    action="rollback_and_block",
                    reason=reason,
                    rollout_id=state.rollout_id,
                    stable_version=state.stable_version,
                    canary_version=None,
                    stage="stable",
                    canary_ratio=0.0,
                    evaluated_at=eff_ts,
                    canary_metrics=canary_metrics,
                    stable_metrics=stable_metrics,
                )
                self._last_transition = res
                return res

            elapsed_sec = max(0.0, ts - state.stage_started_at)
            t = self.thresholds
            is_canary_20 = state.stage == "canary_20" or (
                state.stage != "canary_50" and state.canary_ratio <= 0.25
            )
            is_canary_50 = state.stage == "canary_50" or (
                state.stage != "canary_20" and state.canary_ratio >= 0.45
            )

            if (
                is_canary_20
                and canary_metrics.sessions >= t.canary20_min_sessions
                and elapsed_sec >= t.canary20_min_hours * 3600.0
            ):
                eff_ts = max(ts, float(state.stage_started_at), float(state.updated_at))
                next_state = ActiveRolloutState(
                    rollout_id=state.rollout_id,
                    stable_version=state.stable_version,
                    canary_version=canary_ver,
                    canary_ratio=0.50,
                    stage="canary_50",
                    stage_started_at=eff_ts,
                    updated_at=eff_ts,
                )
                self.store.set_active_state(next_state)
                res = TransitionAction(
                    action="promote_to_50",
                    reason="canary20_criteria_met",
                    rollout_id=next_state.rollout_id,
                    stable_version=next_state.stable_version,
                    canary_version=next_state.canary_version,
                    stage=next_state.stage,
                    canary_ratio=next_state.canary_ratio,
                    evaluated_at=eff_ts,
                    canary_metrics=canary_metrics,
                    stable_metrics=stable_metrics,
                )
                self._last_transition = res
                return res

            if (
                is_canary_50
                and canary_metrics.sessions >= t.canary50_min_sessions
                and elapsed_sec >= t.canary50_min_hours * 3600.0
            ):
                eff_ts = max(ts, float(state.stage_started_at), float(state.updated_at))
                next_state = ActiveRolloutState(
                    rollout_id=state.rollout_id,
                    stable_version=canary_ver,
                    canary_version=None,
                    canary_ratio=0.0,
                    stage="stable",
                    stage_started_at=eff_ts,
                    updated_at=eff_ts,
                )
                self.store.set_active_state(next_state)
                res = TransitionAction(
                    action="promote_to_stable",
                    reason="canary50_criteria_met",
                    rollout_id=next_state.rollout_id,
                    stable_version=next_state.stable_version,
                    canary_version=None,
                    stage=next_state.stage,
                    canary_ratio=0.0,
                    evaluated_at=eff_ts,
                    canary_metrics=canary_metrics,
                    stable_metrics=stable_metrics,
                )
                self._last_transition = res
                return res

            res = TransitionAction(
                action="hold",
                reason="awaiting_promotion_criteria",
                rollout_id=state.rollout_id,
                stable_version=state.stable_version,
                canary_version=canary_ver,
                stage=state.stage,
                canary_ratio=state.canary_ratio,
                evaluated_at=ts,
                canary_metrics=canary_metrics,
                stable_metrics=stable_metrics,
            )
            self._last_transition = res
            return res
