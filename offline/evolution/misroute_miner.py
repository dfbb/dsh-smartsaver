"""SQLite telemetry misroute miner building redacted evolution packets for Neon."""

from __future__ import annotations

import contextlib
import json
import math
import os
import sqlite3
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from control_plane.privacy.redactor import redact_secrets


class MisrouteSample(BaseModel):
    """Single suspected misroute event joined with full Clef question probabilities."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    session_id: str
    policy_version: str | None = None
    bucket: str | None = None
    selected_model: str
    thinking: str | None = None
    decision_reason: str | None = None
    misroute_reasons: list[str]
    clef_probs: dict[str, dict[str, float]] = Field(default_factory=dict)
    cache_hit_ratio: float | None = None
    cache_break_count: int = 0
    cache_break_wasted_usd: float = 0.0
    execution_cost_usd: float = 0.0
    classifier_cost_usd: float = 0.0
    e2e_latency_ms: float | None = None
    created_at: float
    extra: dict[str, Any] = Field(default_factory=dict)


class MisroutePacketSummary(BaseModel):
    """Aggregated P5 telemetry summary and extracted misroute samples."""

    model_config = ConfigDict(frozen=True)

    db_path: Path
    total_sidecar_events: int
    misroute_count: int
    meets_min_threshold: bool
    min_new_events: int
    out_packet: Path | None = None
    by_model_counts: dict[str, int]
    misroute_by_model_counts: dict[str, int] = Field(default_factory=dict)
    cache_break_events: int
    total_cache_break_wasted_usd: float = 0.0
    mean_cache_hit_ratio: float | None = None
    samples: list[MisrouteSample]


def _redact_recursive(value: Any) -> Any:
    """Recursively redact secrets from strings, lists, and mappings."""
    if isinstance(value, str):
        cleaned, _ = redact_secrets(value)
        return cleaned
    if isinstance(value, Mapping):
        return {
            redact_secrets(str(k))[0]: _redact_recursive(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_recursive(item) for item in value]
    return value


def _parse_clef_probs(raw: Any) -> dict[str, dict[str, float]]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    if not isinstance(parsed, Mapping):
        return {}

    out: dict[str, dict[str, float]] = {}
    for qid in sorted(parsed.keys(), key=str):
        q_map = parsed[qid]
        if not isinstance(q_map, Mapping):
            continue
        cleaned_opts: dict[str, float] = {}
        for opt in sorted(q_map.keys(), key=str):
            val = q_map[opt]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if math.isfinite(fval):
                    cleaned_opts[str(opt)] = fval
        if cleaned_opts:
            out[str(qid)] = cleaned_opts
    return out


def _parse_extra_json(raw: Any) -> dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    if not isinstance(parsed, Mapping):
        return {}
    redacted = _redact_recursive(dict(parsed))
    return dict(redacted) if isinstance(redacted, Mapping) else {}


def _is_numeric_ge(value: Any, threshold: int) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= threshold
    )


def _extract_misroute_reasons(row: Mapping[str, Any], extra: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if bool(row["misroute_suspected"]):
        reasons.append("misroute_suspected")
    if bool(row["fallback_triggered"]):
        reasons.append("fallback_triggered")
    if bool(extra.get("escalated")):
        reasons.append("escalated")
    if _is_numeric_ge(extra.get("retry_count"), 2):
        reasons.append("retry_count>=2")
    if _is_numeric_ge(extra.get("tool_error_count"), 2):
        reasons.append("tool_error_count>=2")
    if bool(extra.get("user_correction_signal")):
        reasons.append("user_correction_signal")
    return reasons


def _write_json_atomic(data: Mapping[str, Any], out_path: Path) -> None:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def mine_misroute_packet(
    db_path: Path,
    min_new_events: int = 50,
    out_packet: Path | None = None,
    *,
    since_ts: float | None = None,
    max_samples: int | None = 50,
) -> MisroutePacketSummary:
    """Mine ``sidecar_routed`` suspected misroutes & cache breaks from SQLite telemetry."""
    if min_new_events < 0:
        raise ValueError(f"min_new_events must be >= 0, got {min_new_events}")
    if max_samples is not None and max_samples < 0:
        raise ValueError(f"max_samples must be >= 0 or None, got {max_samples}")

    source_db = Path(db_path)
    if not source_db.is_file():
        raise FileNotFoundError(f"Telemetry database not found: {source_db}")

    where_clauses = ["te.route_source = 'sidecar_routed'"]
    params: list[Any] = []
    if since_ts is not None:
        where_clauses.append("te.created_at >= ?")
        params.append(float(since_ts))
    where_sql = " AND ".join(where_clauses)

    query = f"""
        SELECT
            te.id,
            te.trace_id,
            te.session_id,
            te.policy_version,
            te.bucket,
            te.route_source,
            te.selected_model,
            te.thinking,
            te.misroute_suspected,
            te.fallback_triggered,
            te.execution_cost_usd,
            te.classifier_cost_usd,
            te.cache_hit_ratio,
            te.cache_break_count,
            te.cache_break_wasted_usd,
            te.e2e_latency_ms,
            te.extra_json,
            te.created_at,
            rd.clef_probs_json,
            rd.decision_reason,
            rd.cache_break AS rd_cache_break,
            rd.policy_version AS rd_policy_version,
            rd.classifier_cost_usd AS rd_classifier_cost_usd
        FROM telemetry_events te
        LEFT JOIN routing_decisions rd ON te.trace_id = rd.trace_id
        WHERE {where_sql}
        ORDER BY te.created_at ASC, te.id ASC
    """

    with contextlib.closing(sqlite3.connect(source_db, timeout=5.0)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    by_model: Counter[str] = Counter()
    misroute_by_model: Counter[str] = Counter()
    cache_break_events = 0
    total_cache_break_wasted_usd = 0.0
    cache_hit_ratios: list[float] = []
    suspected_samples: list[MisrouteSample] = []

    for raw_row in rows:
        row = dict(raw_row)
        model = str(row["selected_model"])
        by_model[model] += 1

        row_cb_count = int(row["cache_break_count"] or 0)
        rd_cb = bool(row["rd_cache_break"]) if row["rd_cache_break"] is not None else False
        effective_cb_count = max(row_cb_count, 1 if rd_cb else 0)
        if effective_cb_count > 0:
            cache_break_events += 1
        cb_wasted = float(row["cache_break_wasted_usd"] or 0.0)
        total_cache_break_wasted_usd += cb_wasted

        chr_raw = row["cache_hit_ratio"]
        chr_val: float | None = None
        if chr_raw is not None and math.isfinite(float(chr_raw)):
            chr_val = float(chr_raw)
            cache_hit_ratios.append(chr_val)

        extra = _parse_extra_json(row["extra_json"])
        reasons = _extract_misroute_reasons(row, extra)
        if not reasons:
            continue

        misroute_by_model[model] += 1
        decision_reason_raw = row["decision_reason"]
        decision_reason = (
            redact_secrets(str(decision_reason_raw))[0]
            if decision_reason_raw is not None
            else None
        )
        policy_version = row["policy_version"] or row["rd_policy_version"]
        tel_cost = row["classifier_cost_usd"]
        rd_cost = row["rd_classifier_cost_usd"]
        if (
            tel_cost is not None
            and math.isfinite(float(tel_cost))
            and float(tel_cost) > 0.0
        ):
            clf_cost = float(tel_cost)
        elif rd_cost is not None and math.isfinite(float(rd_cost)):
            clf_cost = float(rd_cost)
        else:
            clf_cost = 0.0

        suspected_samples.append(
            MisrouteSample(
                trace_id=str(row["trace_id"]),
                session_id=str(row["session_id"]),
                policy_version=str(policy_version) if policy_version is not None else None,
                bucket=str(row["bucket"]) if row["bucket"] is not None else None,
                selected_model=model,
                thinking=str(row["thinking"]) if row["thinking"] is not None else None,
                decision_reason=decision_reason,
                misroute_reasons=reasons,
                clef_probs=_parse_clef_probs(row["clef_probs_json"]),
                cache_hit_ratio=chr_val,
                cache_break_count=effective_cb_count,
                cache_break_wasted_usd=round(cb_wasted, 6),
                execution_cost_usd=round(float(row["execution_cost_usd"] or 0.0), 6),
                classifier_cost_usd=round(clf_cost, 6),
                e2e_latency_ms=(
                    float(row["e2e_latency_ms"])
                    if row["e2e_latency_ms"] is not None
                    else None
                ),
                created_at=float(row["created_at"]),
                extra=extra,
            )
        )

    suspected_samples.sort(
        key=lambda s: (
            -(1 if s.cache_break_count > 0 else 0),
            -len(s.misroute_reasons),
            -(s.cache_break_wasted_usd + s.execution_cost_usd),
            -s.created_at,
            s.trace_id,
        )
    )
    selected_samples = (
        list(suspected_samples)
        if max_samples is None
        else suspected_samples[:max_samples]
    )

    total_sidecar_events = len(rows)
    misroute_count = len(suspected_samples)
    mean_chr = (
        round(sum(cache_hit_ratios) / len(cache_hit_ratios), 6)
        if cache_hit_ratios
        else None
    )

    out_path = Path(out_packet) if out_packet is not None else None
    summary = MisroutePacketSummary(
        db_path=source_db,
        total_sidecar_events=total_sidecar_events,
        misroute_count=misroute_count,
        meets_min_threshold=(total_sidecar_events >= min_new_events),
        min_new_events=min_new_events,
        out_packet=out_path,
        by_model_counts=dict(sorted(by_model.items())),
        misroute_by_model_counts=dict(sorted(misroute_by_model.items())),
        cache_break_events=cache_break_events,
        total_cache_break_wasted_usd=round(total_cache_break_wasted_usd, 6),
        mean_cache_hit_ratio=mean_chr,
        samples=selected_samples,
    )

    if out_path is not None:
        _write_json_atomic(summary.model_dump(mode="json"), out_path)

    return summary
