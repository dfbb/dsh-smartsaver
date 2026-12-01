"""Authoritative snake_case HTTP contract schemas and JSON Schema exporter for Control Plane v1."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.json_schema import models_json_schema

from control_plane.config_loader.loader import ThinkingMode
from control_plane.storage.db import BucketName, RouteSource


class VisibleMessage(BaseModel):
    """Sanitized visible conversation turn; drops reasoning, tool outputs, and attachments."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    role: str = "user"
    visible: bool = True
    text: str | None = None
    content: str | None = None


class RouteRequest(BaseModel):
    """POST /v1/route payload (strips forbidden fields at validation boundary)."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    session_id: str
    turn_id: str | None = None
    request_text: str = ""
    last_two_visible_messages: list[VisibleMessage | str] = Field(default_factory=list)
    loaded_skill_prefix: str = ""
    has_attachment: bool = False
    candidate_models: list[str] | None = None

    cache_sticky_model: str | None = None
    cache_sticky_thinking: ThinkingMode | None = None
    cache_provider: str | None = None
    cache_sticky_model_family: str | None = None
    cache_sticky_endpoint_family: str | None = None
    prefix_tokens: int = Field(default=0, ge=0)
    expected_new_input_tokens: int = Field(default=0, ge=0)
    expected_output_tokens: int = Field(default=1000, ge=0)
    last_turn_timestamp: float | None = Field(default=None, ge=0.0)
    seconds_since_last_turn: float | None = Field(default=None, ge=0.0)
    cache_ttl_sec: float = Field(default=300.0, ge=0.0)

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("session_id must be a non-empty string")
        return cleaned


class FallbackAction(BaseModel):
    """Single ordered fallback candidate action."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    model_id: str
    thinking: ThinkingMode | None = None


class RouteResponse(BaseModel):
    """POST /v1/route authoritative response."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    trace_id: str
    session_id: str
    route_source: RouteSource = "sidecar_routed"
    selected_model: str
    thinking: ThinkingMode | None
    fallback_chain: list[FallbackAction]
    policy_version: str
    bucket: BucketName
    rollout_id: str
    decision_reason: str
    clef_called: bool
    clef_probs: dict[str, dict[str, float]]
    classifier_cost_usd: float
    clef_latency_ms: float
    local_latency_ms: float
    cache_suppressed_downgrade: bool
    cache_break: bool
    expected_cost_usd: float
    selected_expected_loss: float
    fallback_triggered: bool = False


class TelemetryRequest(BaseModel):
    """POST /v1/telemetry payload (accepts orphan trace_ids from all route sources)."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    trace_id: str
    session_id: str
    policy_version: str | None = None
    bucket: BucketName | None = None
    route_source: RouteSource
    selected_model: str
    thinking: ThinkingMode | None = None
    misroute_suspected: bool = False
    fallback_triggered: bool = False
    execution_cost_usd: float = Field(default=0.0, ge=0.0)
    classifier_cost_usd: float = Field(default=0.0, ge=0.0)
    cache_hit_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    cache_break_count: int = Field(default=0, ge=0)
    cache_break_wasted_usd: float = Field(default=0.0, ge=0.0)
    e2e_latency_ms: float | None = Field(default=None, ge=0.0)
    clef_error: bool = False
    control_plane_error: bool = False
    escalated: bool | None = None
    retry_count: int | None = Field(default=None, ge=0)
    tool_error_count: int | None = Field(default=None, ge=0)
    user_correction_signal: bool | None = None
    extra: dict[str, Any] | None = None
    created_at: float | None = None

    @field_validator("trace_id", "session_id", "selected_model")
    @classmethod
    def _validate_non_empty(cls, value: str, info: Any) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must be a non-empty string")
        return cleaned


class TelemetryResponse(BaseModel):
    """POST /v1/telemetry 202 acknowledgement."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    status: Literal["accepted"] = "accepted"
    event_id: int
    trace_id: str


class HealthResponse(BaseModel):
    """GET /v1/health response."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    status: Literal["ok"] = "ok"
    schema_version: str = "1.0"
    active_policy_version: str
    loaded_versions: list[str]
    sqlite_journal_mode: str


class RolloutStateView(BaseModel):
    """Serialized rollout state snapshot."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    rollout_id: str
    stable_version: str
    canary_version: str | None = None
    canary_ratio: float
    stage: str
    stage_started_at: float
    updated_at: float


class BlockedVersionView(BaseModel):
    """Serialized blocked version entry."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    version: str
    bundle_sha256: str
    blocked_at: float
    reason: str


class RolloutTransitionView(BaseModel):
    """Latest rollout controller evaluation / transition snapshot."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    action: str
    reason: str
    rollout_id: str | None = None
    stable_version: str
    canary_version: str | None = None
    stage: str
    canary_ratio: float
    evaluated_at: float


class StatusResponse(BaseModel):
    """GET /v1/status operational snapshot."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    status: Literal["ok"] = "ok"
    schema_version: str = "1.0"
    rollout: RolloutStateView
    loaded_versions: list[str]
    blocked_versions: list[BlockedVersionView]
    counts: dict[str, int]
    decision_model_id: str
    execution_action_count: int
    last_rollout_transition: RolloutTransitionView | None = None


def build_control_plane_v1_schema() -> dict[str, Any]:
    """Generate the authoritative deterministic JSON Schema for Control Plane v1 HTTP contracts."""
    _, top_level = models_json_schema(
        [
            (RouteRequest, "validation"),
            (RouteResponse, "serialization"),
            (TelemetryRequest, "validation"),
            (TelemetryResponse, "serialization"),
            (HealthResponse, "serialization"),
            (StatusResponse, "serialization"),
        ],
        ref_template="#/$defs/{model}",
        title="ControlPlaneV1Contract",
    )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "ControlPlaneV1Contract",
        "version": "1.0",
        "endpoints": {
            "POST /v1/route": {
                "request": {"$ref": "#/$defs/RouteRequest"},
                "response": {"$ref": "#/$defs/RouteResponse"},
                "status_code": 200,
            },
            "POST /v1/telemetry": {
                "request": {"$ref": "#/$defs/TelemetryRequest"},
                "response": {"$ref": "#/$defs/TelemetryResponse"},
                "status_code": 202,
            },
            "GET /v1/health": {
                "response": {"$ref": "#/$defs/HealthResponse"},
                "status_code": 200,
            },
            "GET /v1/status": {
                "response": {"$ref": "#/$defs/StatusResponse"},
                "status_code": 200,
            },
        },
        "$defs": top_level.get("$defs", {}),
    }


def write_control_plane_v1_schema(out_path: Path) -> Path:
    """Atomically write ``control_plane_v1.schema.json`` from Pydantic definitions."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    schema = build_control_plane_v1_schema()
    payload = (
        json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest
