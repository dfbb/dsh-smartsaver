"""Local FastAPI Control Plane v1 sidecar with Fail-Closed guards, WAL store, and bucketing."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException

from control_plane.api.schemas import (
    BlockedVersionView,
    FallbackAction,
    HealthResponse,
    RolloutStateView,
    RolloutTransitionView,
    RouteRequest,
    RouteResponse,
    StatusResponse,
    TelemetryRequest,
    TelemetryResponse,
    VisibleMessage,
)
from control_plane.config_loader.loader import (
    ActionKey,
    ExecutionAction,
    LoadedConfig,
    load_config,
)
from control_plane.jev_client.client import JevDecisionClient, MalformedDecisionError
from control_plane.policy_engine.cache_cost import (
    CacheControlConfig,
    CacheState,
    estimate_effective_cost,
    is_cache_ttl_active,
)
from control_plane.policy_engine.engine import PolicyEngine, encode_action_key
from control_plane.privacy.redactor import redact_secrets
from control_plane.rollout.bucketer import assign_bucket
from control_plane.rollout.controller import (
    RolloutController,
    RolloutThresholds,
    resolve_fallback_bucket,
)
from control_plane.storage.db import ActiveRolloutState, BucketName, SQLiteStore

logger = logging.getLogger(__name__)


def _extract_visible_messages(
    raw_messages: Sequence[VisibleMessage | str],
) -> list[tuple[str, str]]:
    """Keep at most the last two visible non-tool messages with only (role, text)."""
    cleaned: list[tuple[str, str]] = []
    for item in raw_messages:
        if isinstance(item, str):
            text = item.strip()
            if text:
                cleaned.append(("user", text))
            continue
        if not item.visible:
            continue
        role = item.role.strip() or "user"
        if role.lower() == "tool":
            continue
        text = item.text.strip() if isinstance(item.text, str) else ""
        if not text and isinstance(item.content, str):
            text = item.content.strip()
        if text:
            cleaned.append((role, text))
    return cleaned[-2:]


def _assemble_routing_packet(req: RouteRequest) -> str:
    """Assemble outbound Routing Packet from strictly whitelisted fields only."""
    parts: list[str] = []
    skill_prefix = req.loaded_skill_prefix.strip()
    if skill_prefix:
        parts.append(f"[Loaded Skill Prefix]\n{skill_prefix}")

    visible = _extract_visible_messages(req.last_two_visible_messages)
    if visible:
        msg_lines = "\n".join(f"{role}: {text}" for role, text in visible)
        parts.append(f"[Last Two Visible Messages]\n{msg_lines}")

    request_text = req.request_text.strip()
    if request_text:
        parts.append(f"[Request]\n{request_text}")

    return "\n\n".join(parts)


def _estimate_packet_tokens(text: str) -> int:
    """Fast conservative token estimator handling both whitespace text and CJK."""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    char_estimate = ((ascii_chars + 3) // 4) + non_ascii
    word_estimate = len(text.split())
    return max(word_estimate, char_estimate)


def _load_pricing_file(pricing_path: Path | None) -> dict[str, dict[str, float]] | None:
    if pricing_path is None:
        return None
    path = Path(pricing_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pricing table file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Pricing table {path} must be a JSON object")
    return {
        str(k): {str(pk): float(pv) for pk, pv in v.items()}
        for k, v in raw.items()
        if not str(k).startswith("_") and isinstance(v, Mapping)
    }


def _is_bundle_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "routing_policy.json").is_file()
        and (path / "questions.json").is_file()
        and (path / "model.joblib").is_file()
        and (path / "manifest.json").is_file()
    )


def _load_bundle_engines(
    registry_dir: Path,
    pricing: Mapping[str, Mapping[str, float]] | None,
    cache_cfg: CacheControlConfig | None,
) -> dict[str, PolicyEngine]:
    root = Path(registry_dir)
    if not root.exists():
        raise FileNotFoundError(f"Registry directory not found: {root}")

    bundle_dirs: list[Path] = []
    if _is_bundle_dir(root):
        bundle_dirs.append(root)
    else:
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if _is_bundle_dir(child):
                bundle_dirs.append(child)

    if not bundle_dirs:
        raise FileNotFoundError(f"No valid policy bundles found in {root}")

    engines: dict[str, PolicyEngine] = {}
    for bdir in bundle_dirs:
        engine = PolicyEngine.from_bundle(bdir, pricing=pricing, cache_cfg=cache_cfg)
        engines[engine.policy_version] = engine
    return engines


def _init_rollout_state_if_missing(
    store: SQLiteStore,
    registry_dir: Path,
    engines: Mapping[str, PolicyEngine],
) -> ActiveRolloutState:
    existing = store.get_active_state()
    if existing is not None:
        return existing

    now = time.time()
    active_file = Path(registry_dir) / "active_state.json"
    if active_file.is_file():
        raw = json.loads(active_file.read_text(encoding="utf-8"))
        stable = str(raw.get("stable_version", ""))
        if stable in engines:
            canary_raw = raw.get("canary_version")
            canary = str(canary_raw) if canary_raw and str(canary_raw) in engines else None
            ratio = float(raw.get("canary_ratio", 0.0)) if canary else 0.0
            state = ActiveRolloutState(
                rollout_id=str(raw.get("rollout_id") or f"rollout-{stable}"),
                stable_version=stable,
                canary_version=canary,
                canary_ratio=ratio,
                stage=str(raw.get("stage") or ("canary" if canary and ratio > 0 else "stable")),
                stage_started_at=float(raw.get("stage_started_at", now)),
                updated_at=now,
            )
            return store.set_active_state(state)

    default_stable = "v1" if "v1" in engines else sorted(engines.keys())[0]
    return store.set_active_state(
        ActiveRolloutState(
            rollout_id=f"rollout-{default_stable}",
            stable_version=default_stable,
            canary_version=None,
            canary_ratio=0.0,
            stage="stable",
            stage_started_at=now,
            updated_at=now,
        )
    )


def _filter_candidates(
    raw_candidates: Sequence[str] | None,
    execution_actions: Sequence[ExecutionAction],
    alias_table: Mapping[str, ActionKey],
) -> list[ExecutionAction]:
    if raw_candidates is None:
        return list(execution_actions)

    by_key: dict[ActionKey, ExecutionAction] = {
        (a.model_id, a.thinking): a for a in execution_actions
    }
    selected: list[ExecutionAction] = []
    seen: set[ActionKey] = set()

    for token in raw_candidates:
        cleaned = token.strip()
        if not cleaned:
            continue
        matched_here = False
        for action in execution_actions:
            key: ActionKey = (action.model_id, action.thinking)
            encoded_pipe = encode_action_key(key)
            encoded_colon = f"{action.model_id}:{action.thinking or 'null'}"
            if cleaned in (action.model_id, encoded_pipe, encoded_colon):
                matched_here = True
                if key not in seen:
                    seen.add(key)
                    selected.append(action)
        if not matched_here and cleaned in alias_table:
            target_key = alias_table[cleaned]
            target_action = by_key.get(target_key)
            if target_action is not None and target_key not in seen:
                seen.add(target_key)
                selected.append(target_action)
    return selected


def _build_cache_state(
    req: RouteRequest,
    execution_actions: Sequence[ExecutionAction],
    now_ts: float,
) -> CacheState:
    matched: ExecutionAction | None = None
    if req.cache_sticky_model is not None:
        for action in execution_actions:
            if action.model_id == req.cache_sticky_model and (
                req.cache_sticky_thinking is None or action.thinking == req.cache_sticky_thinking
            ):
                matched = action
                break

    if req.seconds_since_last_turn is not None:
        seconds_since = float(req.seconds_since_last_turn)
    elif req.last_turn_timestamp is not None:
        seconds_since = max(0.0, now_ts - float(req.last_turn_timestamp))
    else:
        seconds_since = float("inf")

    sticky_model_family = req.cache_sticky_model_family or (
        matched.model_family if matched is not None else None
    )
    sticky_endpoint_family = req.cache_sticky_endpoint_family
    if sticky_endpoint_family is None and req.cache_provider and ":" in req.cache_provider:
        sticky_endpoint_family = req.cache_provider
    if sticky_endpoint_family is None and matched is not None:
        sticky_endpoint_family = matched.endpoint_family

    return CacheState(
        sticky_model=req.cache_sticky_model,
        sticky_thinking=req.cache_sticky_thinking,
        sticky_model_family=sticky_model_family,
        sticky_endpoint_family=sticky_endpoint_family,
        prefix_tokens=req.prefix_tokens,
        expected_new_tokens=req.expected_new_input_tokens,
        seconds_since_last_turn=seconds_since,
        cache_ttl_sec=req.cache_ttl_sec,
    )


def _build_fail_closed_fallback_chain(
    strong_anchor: ExecutionAction,
    candidates: Sequence[ExecutionAction],
) -> list[FallbackAction]:
    chain: list[FallbackAction] = []
    seen: set[ActionKey] = {(strong_anchor.model_id, strong_anchor.thinking)}
    for cand in candidates:
        key: ActionKey = (cand.model_id, cand.thinking)
        if key in seen:
            continue
        seen.add(key)
        chain.append(FallbackAction(model_id=cand.model_id, thinking=cand.thinking))
    return chain


def _resolve_engine_for_version(
    engines: dict[str, PolicyEngine],
    engines_lock: threading.RLock,
    store: SQLiteStore,
    registry_dir: Path,
    version: str,
    bucket: BucketName,
    pricing: Mapping[str, Mapping[str, float]] | None,
    cache_cfg: CacheControlConfig | None,
    fallback_version: str,
) -> tuple[PolicyEngine, str, BucketName]:
    with engines_lock:
        engine = engines.get(version)
        if engine is not None:
            if (
                engine.policy_version == version
                and not store.is_version_blocked(version, engine.bundle_sha256)
            ):
                return engine, version, bucket
            if bucket == "canary" and fallback_version in engines:
                return engines[fallback_version], fallback_version, "stable"

        candidate_dir = Path(registry_dir) / version
        if _is_bundle_dir(candidate_dir):
            try:
                loaded = PolicyEngine.from_bundle(
                    candidate_dir, pricing=pricing, cache_cfg=cache_cfg
                )
                if loaded.policy_version != version:
                    raise ValueError(
                        f"Bundle policy_version {loaded.policy_version!r} does not match {version!r}"
                    )
                if store.is_version_blocked(version, loaded.bundle_sha256):
                    raise ValueError(
                        f"Bundle {version!r} (sha256={loaded.bundle_sha256}) is blocked"
                    )
                engines[loaded.policy_version] = loaded
                return loaded, version, bucket
            except Exception:
                if bucket != "canary":
                    raise

        fallback = engines.get(fallback_version)
        if fallback is None:
            raise KeyError(f"Unknown policy version {version!r}")
        return fallback, fallback_version, "stable"


def create_app(
    config: LoadedConfig,
    registry_dir: Path,
    db_path: Path,
    jev_client: JevDecisionClient | None = None,
    *,
    pricing_path: Path | None = None,
    max_packet_tokens: int = 4000,
    cache_cfg: CacheControlConfig | None = None,
    rollout_thresholds: RolloutThresholds | None = None,
    auto_evaluate_rollout: bool = True,
    rollout_eval_interval_sec: float | None = 60.0,
) -> FastAPI:
    """Create the local FastAPI Control Plane v1 application."""
    if max_packet_tokens <= 0:
        raise ValueError(f"max_packet_tokens must be positive, got {max_packet_tokens}")

    resolved_registry = Path(registry_dir)
    pricing = _load_pricing_file(pricing_path)
    engines = _load_bundle_engines(resolved_registry, pricing, cache_cfg)
    engines_lock = threading.RLock()
    store = SQLiteStore(Path(db_path))
    initial_state = _init_rollout_state_if_missing(store, resolved_registry, engines)
    if initial_state.canary_version is not None:
        canary_ver = initial_state.canary_version
        canary_engine = engines.get(canary_ver)
        reg_sha = store.get_candidate_bundle_sha256(canary_ver)
        engine_sha = canary_engine.bundle_sha256 if canary_engine is not None else None
        if store.is_version_blocked(canary_ver, engine_sha) or (
            reg_sha is not None and store.is_version_blocked(canary_ver, reg_sha)
        ):
            now_ts = max(
                time.time(),
                float(initial_state.stage_started_at),
                float(initial_state.updated_at),
            )
            initial_state = store.set_active_state(
                ActiveRolloutState(
                    rollout_id=initial_state.rollout_id,
                    stable_version=initial_state.stable_version,
                    canary_version=None,
                    canary_ratio=0.0,
                    stage="stable",
                    stage_started_at=now_ts,
                    updated_at=now_ts,
                )
            )
        elif canary_engine is not None and reg_sha is None:
            store.save_candidate_bundle(
                canary_ver,
                canary_engine.bundle_sha256,
                registered_at=initial_state.stage_started_at,
            )

    rollout_controller = RolloutController(
        store,
        thresholds=rollout_thresholds or RolloutThresholds(),
    )

    owns_jev_client = jev_client is None
    active_jev_client = (
        jev_client if jev_client is not None else JevDecisionClient(config.decision_model)
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if owns_jev_client:
            await active_jev_client.__aenter__()
        eval_task: asyncio.Task[None] | None = None
        if (
            auto_evaluate_rollout
            and rollout_eval_interval_sec is not None
            and rollout_eval_interval_sec > 0.0
        ):

            def _run_periodic_eval() -> None:
                if getattr(store, "_closed", False):
                    return
                active_state = store.get_active_state()
                if active_state is not None and active_state.canary_version is not None:
                    rollout_controller.evaluate_and_transition()

            async def _periodic_rollout_eval() -> None:
                while True:
                    await asyncio.sleep(rollout_eval_interval_sec)
                    try:
                        await asyncio.to_thread(_run_periodic_eval)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("Periodic rollout evaluation failed")

            eval_task = asyncio.create_task(_periodic_rollout_eval())
        try:
            yield
        finally:
            if eval_task is not None:
                eval_task.cancel()
                await asyncio.gather(eval_task, return_exceptions=True)
            if owns_jev_client:
                await active_jev_client.aclose()
            store.close()

    app = FastAPI(
        title="dsh-smartsaver control plane",
        version="1.0",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.engines = engines
    app.state.config = config
    app.state.jev_client = active_jev_client
    app.state.registry_dir = resolved_registry
    app.state.rollout_controller = rollout_controller

    def _fail_closed_response(
        *,
        trace_id: str,
        req: RouteRequest,
        rollout_id: str,
        policy_version: str,
        bucket: str,
        engine: PolicyEngine,
        cache_state: CacheState,
        candidates: Sequence[ExecutionAction],
        reason: str,
        clef_called: bool,
        classifier_cost_usd: float,
        clef_latency_ms: float,
        t_req_start: float,
        clef_wall_ms: float,
        now_ts: float,
    ) -> RouteResponse:
        strong = config.strong_anchor
        anchor_cost, anchor_warm = estimate_effective_cost(
            strong,
            cache_state,
            engine.pricing,
            engine.cache_cfg,
            expected_output_tokens=req.expected_output_tokens,
        )
        sticky_active = is_cache_ttl_active(cache_state)
        cache_break = bool(sticky_active and not anchor_warm)
        selected_loss = (
            classifier_cost_usd + anchor_cost + 0.5 * engine.cache_cfg.default_rework_cost_usd
        )
        fallback_chain = _build_fail_closed_fallback_chain(strong, candidates)
        local_latency_ms = max(
            0.0, (time.perf_counter() - t_req_start) * 1000.0 - clef_wall_ms
        )
        store.insert_routing_decision(
            trace_id=trace_id,
            session_id=req.session_id,
            rollout_id=rollout_id,
            policy_version=policy_version,
            bucket=bucket,
            selected_model=strong.model_id,
            thinking=strong.thinking,
            decision_reason=reason,
            clef_called=clef_called,
            clef_probs={},
            classifier_cost_usd=classifier_cost_usd,
            clef_latency_ms=clef_latency_ms,
            local_latency_ms=local_latency_ms,
            cache_suppressed_downgrade=False,
            cache_break=cache_break,
            created_at=now_ts,
        )
        return RouteResponse(
            trace_id=trace_id,
            session_id=req.session_id,
            route_source="sidecar_routed",
            selected_model=strong.model_id,
            thinking=strong.thinking,
            fallback_chain=fallback_chain,
            policy_version=policy_version,
            bucket="canary" if bucket == "canary" else "stable",
            rollout_id=rollout_id,
            decision_reason=reason,
            clef_called=clef_called,
            clef_probs={},
            classifier_cost_usd=classifier_cost_usd,
            clef_latency_ms=clef_latency_ms,
            local_latency_ms=local_latency_ms,
            cache_suppressed_downgrade=False,
            cache_break=cache_break,
            expected_cost_usd=float(anchor_cost),
            selected_expected_loss=float(selected_loss),
            fallback_triggered=(reason == "fail_closed_classifier_error"),
        )

    @app.post("/v1/route", response_model=RouteResponse)
    async def post_route(req: RouteRequest) -> RouteResponse:
        t_req_start = time.perf_counter()
        now_ts = time.time()
        trace_id = f"rt-{uuid.uuid4().hex}"

        # 1. Assemble sanitized Routing Packet from whitelisted fields only.
        packet_text = _assemble_routing_packet(req)
        state = store.get_active_state()
        if state is None:
            state = _init_rollout_state_if_missing(store, resolved_registry, engines)

        bucket, policy_version = assign_bucket(
            store=store,
            session_id=req.session_id,
            rollout_id=state.rollout_id,
            stable_version=state.stable_version,
            canary_version=state.canary_version,
            canary_ratio=state.canary_ratio,
        )
        engine, policy_version, bucket = _resolve_engine_for_version(
            engines,
            engines_lock,
            store,
            resolved_registry,
            policy_version,
            bucket,
            pricing,
            cache_cfg,
            state.stable_version,
        )
        cache_state = _build_cache_state(req, config.execution_actions, now_ts)
        candidates = _filter_candidates(
            req.candidate_models, config.execution_actions, engine.alias_table
        )

        # 2. Fail-Closed before calling Clef on attachment or clipped packet (>max_packet_tokens).
        if req.has_attachment:
            return _fail_closed_response(
                trace_id=trace_id,
                req=req,
                rollout_id=state.rollout_id,
                policy_version=policy_version,
                bucket=bucket,
                engine=engine,
                cache_state=cache_state,
                candidates=candidates,
                reason="fail_closed_attachment",
                clef_called=False,
                classifier_cost_usd=0.0,
                clef_latency_ms=0.0,
                t_req_start=t_req_start,
                clef_wall_ms=0.0,
                now_ts=now_ts,
            )

        if _estimate_packet_tokens(packet_text) > max_packet_tokens:
            return _fail_closed_response(
                trace_id=trace_id,
                req=req,
                rollout_id=state.rollout_id,
                policy_version=policy_version,
                bucket=bucket,
                engine=engine,
                cache_state=cache_state,
                candidates=candidates,
                reason="fail_closed_clipped_packet",
                clef_called=False,
                classifier_cost_usd=0.0,
                clef_latency_ms=0.0,
                t_req_start=t_req_start,
                clef_wall_ms=0.0,
                now_ts=now_ts,
            )

        # 3. Single-call Jev/Clef classification with all frozen questions verbatim.
        outbound_packet = (
            redact_secrets(packet_text)[0]
            if getattr(active_jev_client, "redact_enabled", True)
            else packet_text
        )
        t_clef_start = time.perf_counter()
        try:
            call_res = active_jev_client.classify_once(outbound_packet, engine.questions)
            decision_result = (
                await call_res if inspect.isawaitable(call_res) else call_res
            )
        except (MalformedDecisionError, TimeoutError, httpx.HTTPError, ValueError):
            clef_wall_ms = (time.perf_counter() - t_clef_start) * 1000.0
            clef_cost = float(
                getattr(active_jev_client, "cost_per_call_usd", engine.classifier_cost_usd)
            )
            return _fail_closed_response(
                trace_id=trace_id,
                req=req,
                rollout_id=state.rollout_id,
                policy_version=policy_version,
                bucket=bucket,
                engine=engine,
                cache_state=cache_state,
                candidates=candidates,
                reason="fail_closed_classifier_error",
                clef_called=True,
                classifier_cost_usd=clef_cost,
                clef_latency_ms=clef_wall_ms,
                t_req_start=t_req_start,
                clef_wall_ms=clef_wall_ms,
                now_ts=now_ts,
            )
        clef_wall_ms = (time.perf_counter() - t_clef_start) * 1000.0

        # 4 & 5. PolicyEngine decision (handles critical 'unclear', invalid probs, empty candidates).
        route_decision = engine.choose(
            decision_result.probabilities,
            candidates,
            cache_state,
            config.strong_anchor,
            expected_output_tokens=req.expected_output_tokens,
        )
        persisted_probs = (
            {}
            if route_decision.decision_reason == "fail_closed_invalid_probs"
            else decision_result.probabilities
        )
        clef_cost = float(decision_result.classifier_cost_usd)
        clef_latency_ms = float(decision_result.latency_ms)
        expected_loss = route_decision.selected_expected_loss
        if not math.isfinite(expected_loss):
            expected_loss = 0.0

        local_latency_ms = max(
            0.0, (time.perf_counter() - t_req_start) * 1000.0 - clef_wall_ms
        )
        store.insert_routing_decision(
            trace_id=trace_id,
            session_id=req.session_id,
            rollout_id=state.rollout_id,
            policy_version=policy_version,
            bucket=bucket,
            selected_model=route_decision.selected_model,
            thinking=route_decision.thinking,
            decision_reason=route_decision.decision_reason,
            clef_called=True,
            clef_probs=persisted_probs,
            classifier_cost_usd=clef_cost,
            clef_latency_ms=clef_latency_ms,
            local_latency_ms=local_latency_ms,
            cache_suppressed_downgrade=route_decision.cache_suppressed_downgrade,
            cache_break=route_decision.cache_break,
            created_at=now_ts,
        )

        fallback_chain = [
            FallbackAction(model_id=item["model_id"] or "", thinking=item["thinking"])  # type: ignore[arg-type]
            for item in route_decision.fallback_chain
        ]
        return RouteResponse(
            trace_id=trace_id,
            session_id=req.session_id,
            route_source="sidecar_routed",
            selected_model=route_decision.selected_model,
            thinking=route_decision.thinking,
            fallback_chain=fallback_chain,
            policy_version=policy_version,
            bucket=bucket,
            rollout_id=state.rollout_id,
            decision_reason=route_decision.decision_reason,
            clef_called=True,
            clef_probs=persisted_probs,
            classifier_cost_usd=clef_cost,
            clef_latency_ms=clef_latency_ms,
            local_latency_ms=local_latency_ms,
            cache_suppressed_downgrade=route_decision.cache_suppressed_downgrade,
            cache_break=route_decision.cache_break,
            expected_cost_usd=route_decision.expected_cost_usd,
            selected_expected_loss=expected_loss,
            fallback_triggered=False,
        )

    @app.post("/v1/telemetry", response_model=TelemetryResponse, status_code=202)
    def post_telemetry(req: TelemetryRequest) -> TelemetryResponse:
        extra_payload: dict[str, Any] = dict(req.extra or {})
        for signal_key in (
            "escalated",
            "retry_count",
            "tool_error_count",
            "user_correction_signal",
        ):
            val = getattr(req, signal_key)
            if val is not None:
                extra_payload[signal_key] = val

        inferred_misroute = (
            req.misroute_suspected
            or bool(req.escalated)
            or (req.retry_count is not None and req.retry_count >= 2)
            or (req.tool_error_count is not None and req.tool_error_count >= 2)
            or bool(req.user_correction_signal)
        )
        resolved_bucket = req.bucket
        if (
            req.route_source == "sidecar_fallback"
            and req.policy_version in (None, "fallback")
            and req.bucket in (None, "stable")
        ):
            active_for_fb = store.get_active_state()
            if active_for_fb is not None:
                resolved_bucket = resolve_fallback_bucket(
                    store, active_for_fb, req.session_id
                )

        event_id = store.insert_telemetry_event(
            trace_id=req.trace_id,
            session_id=req.session_id,
            policy_version=req.policy_version,
            bucket=resolved_bucket,
            route_source=req.route_source,
            selected_model=req.selected_model,
            thinking=req.thinking,
            misroute_suspected=inferred_misroute,
            fallback_triggered=req.fallback_triggered,
            execution_cost_usd=req.execution_cost_usd,
            classifier_cost_usd=req.classifier_cost_usd,
            cache_hit_ratio=req.cache_hit_ratio,
            cache_break_count=req.cache_break_count,
            cache_break_wasted_usd=req.cache_break_wasted_usd,
            e2e_latency_ms=req.e2e_latency_ms,
            clef_error=req.clef_error,
            control_plane_error=req.control_plane_error,
            extra=extra_payload or None,
            created_at=req.created_at,
        )
        if auto_evaluate_rollout:
            try:
                active_state = store.get_active_state()
                if active_state is not None and active_state.canary_version is not None:
                    raw_eval_ts = (
                        float(req.created_at) if req.created_at is not None else time.time()
                    )
                    eval_ts = max(
                        raw_eval_ts,
                        float(active_state.stage_started_at),
                        float(active_state.updated_at),
                    )
                    rollout_controller.evaluate_and_transition(now_ts=eval_ts)
            except Exception:
                logger.exception("Post-telemetry rollout evaluation failed")
        return TelemetryResponse(status="accepted", event_id=event_id, trace_id=req.trace_id)

    @app.get("/v1/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        state = store.get_active_state()
        if state is None:
            raise HTTPException(status_code=503, detail="Rollout state not initialized")
        with engines_lock:
            loaded_versions = sorted(engines.keys())
        return HealthResponse(
            status="ok",
            schema_version="1.0",
            active_policy_version=state.stable_version,
            loaded_versions=loaded_versions,
            sqlite_journal_mode=store.get_journal_mode(),
        )

    @app.get("/v1/status", response_model=StatusResponse)
    def get_status() -> StatusResponse:
        state = store.get_active_state()
        if state is None:
            raise HTTPException(status_code=503, detail="Rollout state not initialized")
        with engines_lock:
            loaded_versions = sorted(engines.keys())
        blocked = [BlockedVersionView(**row) for row in store.list_blocked_versions()]
        last_tx = rollout_controller.last_transition
        last_tx_view = (
            RolloutTransitionView(
                action=last_tx.action,
                reason=last_tx.reason,
                rollout_id=last_tx.rollout_id,
                stable_version=last_tx.stable_version,
                canary_version=last_tx.canary_version,
                stage=last_tx.stage,
                canary_ratio=last_tx.canary_ratio,
                evaluated_at=last_tx.evaluated_at,
            )
            if last_tx is not None
            else None
        )
        return StatusResponse(
            status="ok",
            schema_version="1.0",
            rollout=RolloutStateView(
                rollout_id=state.rollout_id,
                stable_version=state.stable_version,
                canary_version=state.canary_version,
                canary_ratio=state.canary_ratio,
                stage=state.stage,
                stage_started_at=state.stage_started_at,
                updated_at=state.updated_at,
            ),
            loaded_versions=loaded_versions,
            blocked_versions=blocked,
            counts=store.get_counts(),
            decision_model_id=config.decision_model.model_id,
            execution_action_count=len(config.execution_actions),
            last_rollout_transition=last_tx_view,
        )

    return app


def _parse_bool_env(raw: str | None, *, default: bool = False) -> bool:
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in {"true", "1", "yes", "on"}:
        return True
    if cleaned in {"false", "0", "no", "off"}:
        return False
    raise ValueError(
        f"Invalid boolean value {raw!r} for DSH_SMARTSAVER_THINKING_SWITCH_BREAKS_CACHE; "
        "expected 'true'/'1' or 'false'/'0'"
    )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``smartsaver-sidecar``."""
    parser = argparse.ArgumentParser(description="Run local dsh-smartsaver FastAPI sidecar.")
    parser.add_argument(
        "--host",
        default=os.environ.get("DSH_SMARTSAVER_HOST") or "127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DSH_SMARTSAVER_PORT") or "18790"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("DSH_SMARTSAVER_CONFIG") or "docs/config.yaml"),
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path(os.environ.get("DSH_SMARTSAVER_REGISTRY") or "data/registry"),
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("DSH_SMARTSAVER_DB") or "data/control_plane.sqlite"),
    )
    parser.add_argument(
        "--pricing",
        type=Path,
        default=(
            Path(os.environ["DSH_SMARTSAVER_PRICING"])
            if os.environ.get("DSH_SMARTSAVER_PRICING")
            else (Path("data/pricing_table.json") if Path("data/pricing_table.json").is_file() else None)
        ),
    )
    parser.add_argument(
        "--max-packet-tokens",
        type=int,
        default=int(os.environ.get("DSH_SMARTSAVER_MAX_PACKET_TOKENS") or "4000"),
    )
    args = parser.parse_args(argv)

    thinking_switch_breaks_cache = _parse_bool_env(
        os.environ.get("DSH_SMARTSAVER_THINKING_SWITCH_BREAKS_CACHE"),
        default=False,
    )
    config = load_config(args.config)
    app = create_app(
        config=config,
        registry_dir=args.registry,
        db_path=args.db,
        pricing_path=args.pricing,
        max_packet_tokens=args.max_packet_tokens,
        cache_cfg=CacheControlConfig(
            thinking_switch_breaks_cache=thinking_switch_breaks_cache
        ),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
