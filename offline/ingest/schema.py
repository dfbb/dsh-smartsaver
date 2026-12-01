"""Shared Pydantic v2 schemas and normalization helpers for P0 benchmark ingestion."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

FailureType = Literal["value_correct", "format_error", "timeout", "other"]
CostSource = Literal["reported", "derived_from_tokens", "missing"]
SplitName = Literal["discovery", "cv_train", "auto_gate_val", "frozen_milestone_holdout"]

KNOWN_BENCHMARK_SOURCES: tuple[str, ...] = (
    "terminal-bench-4.1",
    "maxxbench",
    "search-swe",
    "terminal-tasks-open",
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9._/-]+")


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


def normalize_thinking(raw: object) -> str | None:
    """Normalize effort/thinking labels, mapping empty/null values to None."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text in {"null", "none_specified", "n/a", "-"}:
        return None
    return text


def normalize_failure_type(
    passed: bool,
    raw_reason: str | None = None,
    *,
    is_timeout: bool = False,
) -> FailureType:
    """Map benchmark-specific outcomes/exceptions into the canonical 4-way failure taxonomy."""
    reason = (raw_reason or "").strip().lower()
    if is_timeout or "timeout" in reason or "timed out" in reason or reason == "to":
        return "timeout"
    if passed:
        return "value_correct"
    if any(tok in reason for tok in ("format", "parse", "schema", "jsondecode", "syntax")):
        return "format_error"
    return "other"


def slugify_group_part(raw: str | None, fallback: str) -> str:
    """Normalize a family/category/repo identifier for group_key composition."""
    candidate = (raw or "").strip().lower()
    if not candidate:
        candidate = fallback.strip().lower()
    if candidate.startswith("https://github.com/"):
        candidate = candidate.removeprefix("https://github.com/")
    elif candidate.startswith("http://github.com/"):
        candidate = candidate.removeprefix("http://github.com/")
    candidate = candidate.removesuffix(".git").strip("/")
    cleaned = _NON_ALNUM_RE.sub("-", candidate).strip("-/")
    return cleaned or fallback.strip().lower()


def parse_iso_duration_sec(started_at: str | None, finished_at: str | None) -> float | None:
    """Compute non-negative elapsed seconds from two ISO-8601 timestamps."""
    if not started_at or not finished_at:
        return None
    try:
        start_dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    delta = (end_dt - start_dt).total_seconds()
    return round(max(0.0, delta), 3)


class NormalizedBenchmarkRecord(BaseModel):
    """Canonical per-trial benchmark record emitted by every benchmark-data/<source>/convert.py."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    task_id: str
    source_benchmark: str
    group_key: str
    task_text: str
    raw_model_id: str
    harness: str
    thinking: str | None = None
    trial_id: str
    passed: bool
    failure_type: FailureType | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    latency_sec: float | None = Field(default=None, ge=0.0)

    @field_validator("thinking", mode="before")
    @classmethod
    def _clean_thinking(cls, v: object) -> str | None:
        return normalize_thinking(v)

    @field_validator(
        "task_id",
        "source_benchmark",
        "group_key",
        "task_text",
        "raw_model_id",
        "harness",
        "trial_id",
    )
    @classmethod
    def _validate_non_empty(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)

    def dedup_key(self) -> tuple[str, str, str, str | None, str]:
        """Return canonical uniqueness tuple for exact trial deduplication."""
        return (self.task_id, self.raw_model_id, self.harness, self.thinking, self.trial_id)


class BenchmarkRow(BaseModel):
    """Aggregated task x (raw_model_id, harness, thinking) wide-table row for offline P0-P3."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    task_id: str
    source_benchmark: str
    group_key: str
    task_text: str
    raw_model_id: str
    canonical_model_id: str | None = None
    harness: str
    thinking: str | None = None
    n_trials: int = Field(ge=1)
    pass_rate: float = Field(ge=0.0, le=1.0)
    failure_type: FailureType | None = None
    input_tokens: float | None = Field(default=None, ge=0.0)
    output_tokens: float | None = Field(default=None, ge=0.0)
    cached_tokens: float | None = Field(default=None, ge=0.0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    cost_source: CostSource
    cost_is_lower_bound: bool = False
    latency_sec: float | None = Field(default=None, ge=0.0)
    is_proxy_mapping: bool = False
    proxy_penalty_usd: float = Field(default=0.0, ge=0.0)
    split: SplitName | None = None

    @field_validator("thinking", mode="before")
    @classmethod
    def _clean_thinking(cls, v: object) -> str | None:
        return normalize_thinking(v)

    @field_validator(
        "task_id",
        "source_benchmark",
        "group_key",
        "task_text",
        "raw_model_id",
        "harness",
    )
    @classmethod
    def _validate_non_empty(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)

    @field_validator("canonical_model_id")
    @classmethod
    def _validate_optional_canonical(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _require_non_empty(v, "canonical_model_id")


_MERGEABLE_TELEMETRY_FIELDS: tuple[str, ...] = (
    "failure_type",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "cost_usd",
    "latency_sec",
)


def _merge_duplicate_record(
    existing: NormalizedBenchmarkRecord,
    candidate: NormalizedBenchmarkRecord,
) -> NormalizedBenchmarkRecord:
    """Resolve duplicate trial keys without silently dropping telemetry or conflicts."""
    key = existing.dedup_key()
    if existing.passed != candidate.passed:
        raise ValueError(
            f"Conflicting 'passed' verdict for duplicate trial {key}: "
            f"{existing.passed!r} vs {candidate.passed!r}"
        )

    updates: dict[str, object] = {}
    enriched_fields: list[str] = []
    conflicting_fields: list[str] = []

    for field_name in _MERGEABLE_TELEMETRY_FIELDS:
        old_val = getattr(existing, field_name)
        new_val = getattr(candidate, field_name)
        if old_val is None and new_val is not None:
            updates[field_name] = new_val
            enriched_fields.append(field_name)
        elif field_name == "failure_type" and new_val == "timeout" and old_val != "timeout":
            updates[field_name] = "timeout"
            conflicting_fields.append(f"{field_name}({old_val!r}->{new_val!r})")
        elif old_val is not None and new_val is not None and old_val != new_val:
            conflicting_fields.append(f"{field_name}({old_val!r} vs {new_val!r})")

    if enriched_fields:
        logger.warning(
            "Enriched duplicate trial %s with missing telemetry fields from later record: %s",
            key,
            ", ".join(enriched_fields),
        )
    if conflicting_fields:
        logger.warning(
            "Duplicate trial %s has differing field values (%s)",
            key,
            "; ".join(conflicting_fields),
        )

    if not updates:
        return existing
    return NormalizedBenchmarkRecord.model_validate({**existing.model_dump(), **updates})


def deduplicate_records(
    records: Iterable[NormalizedBenchmarkRecord],
) -> list[NormalizedBenchmarkRecord]:
    """Deduplicate records by (task_id, raw_model_id, harness, thinking, trial_id)."""
    by_key: dict[tuple[str, str, str, str | None, str], NormalizedBenchmarkRecord] = {}
    for rec in records:
        key = rec.dedup_key()
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = rec
        else:
            by_key[key] = _merge_duplicate_record(existing, rec)
    return list(by_key.values())


def write_normalized_jsonl(
    records: Iterable[NormalizedBenchmarkRecord],
    out_jsonl: Path,
) -> int:
    """Deduplicate, sort deterministically, and write NormalizedBenchmarkRecord JSONL."""
    unique = deduplicate_records(records)
    unique.sort(
        key=lambda r: (
            r.task_id,
            r.raw_model_id,
            r.harness,
            r.thinking or "",
            r.trial_id,
        )
    )
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [rec.model_dump_json() for rec in unique]
    content = "\n".join(lines) + ("\n" if lines else "")
    out_path.write_text(content, encoding="utf-8")
    return len(unique)
