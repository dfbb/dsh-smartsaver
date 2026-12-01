"""Orchestrate P0 benchmark adapters, fuse normalized records, and freeze grouped 4-way splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict

from offline.ingest.schema import (
    KNOWN_BENCHMARK_SOURCES,
    BenchmarkRow,
    CostSource,
    FailureType,
    NormalizedBenchmarkRecord,
    SplitName,
    deduplicate_records,
    normalize_failure_type,
    normalize_thinking,
)

SPLIT_NAMES: tuple[SplitName, ...] = (
    "discovery",
    "cv_train",
    "auto_gate_val",
    "frozen_milestone_holdout",
)
SPLIT_RATIOS: dict[SplitName, float] = {
    "discovery": 0.25,
    "cv_train": 0.45,
    "auto_gate_val": 0.15,
    "frozen_milestone_holdout": 0.15,
}
_FAILURE_PRIORITY: dict[FailureType, int] = {
    "timeout": 3,
    "format_error": 2,
    "other": 1,
    "value_correct": 0,
}


class DatasetSummary(BaseModel):
    """Summary metrics emitted after building the unified P0 dataset and split manifest."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    total_tasks: int
    total_rows: int
    per_source_task_counts: dict[str, int]
    non_empty_task_text_rate: float
    split_task_counts: dict[str, int]
    split_group_counts: dict[str, int]
    coverage_matrix: dict[str, dict[str, int]]
    strict_common_intersection: dict[str, Any]
    search_swe_score_distribution: dict[str, Any]
    unmapped_raw_models: list[str]
    manifest_sha256: str
    out_parquet: Path
    out_manifest: Path


def _discover_sources(benchmark_data_dir: Path, sources: list[str] | None) -> list[str]:
    if sources is not None:
        return list(sources)
    ordered: list[str] = []
    for known in KNOWN_BENCHMARK_SOURCES:
        sdir = benchmark_data_dir / known
        if (sdir / "download.py").is_file() and (sdir / "convert.py").is_file():
            ordered.append(known)
    for child in sorted(benchmark_data_dir.iterdir()):
        if (
            child.is_dir()
            and child.name not in ordered
            and (child / "download.py").is_file()
            and (child / "convert.py").is_file()
        ):
            ordered.append(child.name)
    if not ordered:
        raise FileNotFoundError(f"No benchmark adapters found under {benchmark_data_dir}")
    return ordered


def run_all_benchmark_adapters(
    benchmark_data_dir: Path,
    raw_dir: Path,
    sources: list[str] | None = None,
    *,
    python_executable: str | None = None,
    max_bytes: int | None = None,
) -> list[Path]:
    """Run each source's download.py and convert.py sequentially and return JSONL paths."""
    bdir = Path(benchmark_data_dir)
    rdir = Path(raw_dir)
    norm_dir = rdir / "normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)
    py_exe = python_executable or sys.executable
    selected = _discover_sources(bdir, sources)

    outputs: list[Path] = []
    for source in selected:
        src_dir = bdir / source
        download_script = src_dir / "download.py"
        convert_script = src_dir / "convert.py"
        if not download_script.is_file() or not convert_script.is_file():
            raise FileNotFoundError(
                f"Adapter {source!r} must provide both download.py and convert.py in {src_dir}"
            )

        src_raw_dir = rdir / source
        src_raw_dir.mkdir(parents=True, exist_ok=True)
        dl_cmd = [py_exe, str(download_script), "--out-dir", str(src_raw_dir)]
        if max_bytes is not None:
            dl_cmd.extend(["--max-bytes", str(max_bytes)])
        subprocess.run(dl_cmd, check=True)

        out_jsonl = norm_dir / f"{source}.jsonl"
        conv_cmd = [
            py_exe,
            str(convert_script),
            "--raw-dir",
            str(src_raw_dir),
            "--out-jsonl",
            str(out_jsonl),
        ]
        subprocess.run(conv_cmd, check=True)
        outputs.append(out_jsonl)

    return outputs


def _load_pricing_table(pricing_table_path: Path) -> dict[str, dict[str, float]]:
    raw = json.loads(Path(pricing_table_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Pricing table {pricing_table_path} must be a JSON object")
    parsed: dict[str, dict[str, float]] = {}
    for model_id, entry in raw.items():
        if str(model_id).startswith("_"):
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Pricing entry for {model_id!r} must be a JSON object")
        in_price = float(entry["in"])
        cached_in = float(entry["cached_in"])
        out_price = float(entry["out"])
        default_cw = in_price * 1.25 if str(model_id).startswith("claude") else in_price
        cache_write = float(entry.get("cache_write", default_cw))
        parsed[str(model_id)] = {
            "in": in_price,
            "cached_in": cached_in,
            "out": out_price,
            "cache_write": cache_write,
        }
    return parsed


def _load_model_mapping(model_mapping_path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(Path(model_mapping_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Model mapping {model_mapping_path} must be a JSON object")
    return {
        str(k): dict(v)
        for k, v in raw.items()
        if not str(k).startswith("_") and isinstance(v, dict)
    }


def _resolve_model_mapping(
    raw_model_id: str,
    harness: str,
    thinking: str | None,
    mapping_table: Mapping[str, Mapping[str, Any]],
) -> tuple[str | None, str | None, bool, float]:
    """Resolve raw (model, harness, thinking) to canonical model, thinking, and proxy flags."""
    candidates: list[str] = []
    if thinking is not None:
        candidates.append(f"{raw_model_id}|{harness}|{thinking}")
        candidates.append(f"{raw_model_id}|{thinking}")
    else:
        candidates.append(f"{raw_model_id}|{harness}|null")
    candidates.append(f"{raw_model_id}|{harness}")
    candidates.append(raw_model_id)

    for key in candidates:
        entry = mapping_table.get(key)
        if entry is None:
            continue
        raw_canonical = entry.get("canonical_model_id")
        canonical = str(raw_canonical).strip() if raw_canonical is not None else None
        if canonical == "":
            canonical = None
        if "thinking" in entry:
            resolved_thinking = normalize_thinking(entry["thinking"])
        else:
            resolved_thinking = thinking
        is_proxy = bool(entry.get("is_proxy", False))
        penalty = float(entry.get("proxy_penalty_usd", 0.0))
        return canonical, resolved_thinking, is_proxy, penalty

    return None, thinking, False, 0.0


def _resolve_trial_cost(
    rec: NormalizedBenchmarkRecord,
    canonical_model_id: str | None,
    pricing_table: Mapping[str, Mapping[str, float]],
) -> tuple[float | None, CostSource, bool]:
    """Compute per-trial cost_usd, cost_source, and lower-bound flag per Review Focus #2."""
    is_timeout = rec.failure_type == "timeout"
    if rec.cost_usd is not None and (rec.cost_usd > 0.0 or not is_timeout):
        return float(rec.cost_usd), "reported", is_timeout

    if (
        canonical_model_id is not None
        and canonical_model_id in pricing_table
        and rec.input_tokens is not None
        and rec.output_tokens is not None
    ):
        cached = rec.cached_tokens or 0
        total_tokens = rec.input_tokens + rec.output_tokens + cached
        if not is_timeout or total_tokens > 0:
            price = pricing_table[canonical_model_id]
            uncached_in = (
                rec.input_tokens - cached if cached <= rec.input_tokens else rec.input_tokens
            )
            derived_usd = (
                uncached_in * price["in"]
                + cached * price["cached_in"]
                + rec.output_tokens * price["out"]
            ) / 1_000_000.0
            return round(derived_usd, 8), "derived_from_tokens", is_timeout

    return None, "missing", is_timeout


def _aggregate_failure_type(records: list[NormalizedBenchmarkRecord]) -> FailureType:
    failed = [r for r in records if not r.passed]
    if not failed:
        if any(r.failure_type == "timeout" for r in records):
            return "timeout"
        return "value_correct"

    counts: Counter[FailureType] = Counter()
    for rec in failed:
        ftype = rec.failure_type or normalize_failure_type(rec.passed, None)
        counts[ftype] += 1
    return max(counts, key=lambda ft: (counts[ft], _FAILURE_PRIORITY[ft]))


def _mean_or_none(values: Iterable[float | int | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(sum(present) / len(present))


def _grouped_four_way_split(
    task_meta: Mapping[str, tuple[str, str]],
    seed: int,
) -> dict[str, SplitName]:
    """Assign each task's group_key atomically to discovery/cv_train/auto_gate_val/holdout."""
    groups_map: dict[str, tuple[str, list[str]]] = {}
    source_totals: Counter[str] = Counter()
    for task_id, (source, group_key) in sorted(task_meta.items()):
        source_totals[source] += 1
        if group_key not in groups_map:
            groups_map[group_key] = (source, [task_id])
        else:
            existing_src, tids = groups_map[group_key]
            if existing_src != source:
                raise ValueError(
                    f"group_key {group_key!r} spans multiple sources: {existing_src!r} vs {source!r}"
                )
            tids.append(task_id)

    total_tasks = sum(len(tids) for _, tids in groups_map.values())
    if total_tasks == 0:
        return {}

    group_items = list(groups_map.items())
    rng = random.Random(seed)
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1][1]), reverse=True)

    global_targets = {sp: total_tasks * SPLIT_RATIOS[sp] for sp in SPLIT_NAMES}
    source_targets = {
        src: {sp: src_cnt * SPLIT_RATIOS[sp] for sp in SPLIT_NAMES}
        for src, src_cnt in source_totals.items()
    }
    global_counts: Counter[SplitName] = Counter()
    source_counts: dict[str, Counter[SplitName]] = defaultdict(Counter)
    split_group_counts: Counter[SplitName] = Counter()
    group_to_split: dict[str, SplitName] = {}

    n_groups = len(group_items)
    for idx, (_group_key, (src, tids)) in enumerate(group_items):
        k = len(tids)
        remaining = n_groups - idx
        empty_splits = [sp for sp in SPLIT_NAMES if split_group_counts[sp] == 0]
        if n_groups >= len(SPLIT_NAMES) and empty_splits and remaining <= len(empty_splits):
            candidates = empty_splits
        else:
            candidates = list(SPLIT_NAMES)

        best_split = candidates[0]
        best_score = float("inf")
        for sp in candidates:
            g_delta = sum(
                (
                    ((global_counts[s] + (k if s == sp else 0)) - global_targets[s]) ** 2
                    - (global_counts[s] - global_targets[s]) ** 2
                )
                / max(global_targets[s], 1.0)
                for s in SPLIT_NAMES
            )
            s_delta = sum(
                (
                    ((source_counts[src][s] + (k if s == sp else 0)) - source_targets[src][s]) ** 2
                    - (source_counts[src][s] - source_targets[src][s]) ** 2
                )
                / max(source_targets[src][s], 0.5)
                for s in SPLIT_NAMES
            )
            score = g_delta + 0.5 * s_delta
            if score < best_score:
                best_score = score
                best_split = sp

        group_to_split[_group_key] = best_split
        split_group_counts[best_split] += 1
        global_counts[best_split] += k
        source_counts[src][best_split] += k

    task_to_split: dict[str, SplitName] = {}
    for group_key, (_src, tids) in group_items:
        sp = group_to_split[group_key]
        for tid in tids:
            task_to_split[tid] = sp
    return task_to_split


def _compute_manifest_payload_sha256(
    splits: Mapping[str, Iterable[str]],
    task_to_split: Mapping[str, str],
    task_to_group: Mapping[str, str],
    group_to_split: Mapping[str, str],
) -> str:
    canonical = json.dumps(
        {
            "splits": {str(k): sorted(str(t) for t in v) for k, v in sorted(splits.items())},
            "task_to_split": dict(sorted(task_to_split.items())),
            "task_to_group": dict(sorted(task_to_group.items())),
            "group_to_split": dict(sorted(group_to_split.items())),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _load_all_normalized_records(normalized_dir: Path) -> list[NormalizedBenchmarkRecord]:
    ndir = Path(normalized_dir)
    jsonl_files = sorted(ndir.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No normalized *.jsonl files found in {ndir}")

    by_source: dict[str, list[NormalizedBenchmarkRecord]] = defaultdict(list)
    for path in jsonl_files:
        for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = NormalizedBenchmarkRecord.model_validate_json(stripped)
            except Exception as exc:  # pragma: no cover - defensive context message
                raise ValueError(f"Invalid record in {path}:{line_no}: {exc}") from exc
            by_source[rec.source_benchmark].append(rec)

    deduped: list[NormalizedBenchmarkRecord] = []
    for source in sorted(by_source):
        deduped.extend(deduplicate_records(by_source[source]))
    return deduped


def _compute_coverage_and_intersection(
    rows: list[BenchmarkRow],
    task_to_split: Mapping[str, SplitName],
    task_to_source: Mapping[str, str],
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    model_tasks: dict[str, set[str]] = defaultdict(set)
    model_source_tasks: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for row in rows:
        if row.canonical_model_id is None:
            continue
        model_tasks[row.canonical_model_id].add(row.task_id)
        model_source_tasks[row.canonical_model_id][row.source_benchmark].add(row.task_id)

    all_sources = sorted(set(task_to_source.values()))
    coverage_matrix: dict[str, dict[str, int]] = {}
    for model_id in sorted(model_tasks):
        counts: dict[str, int] = {"total": len(model_tasks[model_id])}
        for src in all_sources:
            counts[src] = len(model_source_tasks[model_id].get(src, set()))
        coverage_matrix[model_id] = counts

    models_considered = sorted(model_tasks.keys())
    if models_considered:
        common_ids = sorted(set.intersection(*(model_tasks[m] for m in models_considered)))
    else:
        common_ids = []

    per_split_counts: dict[str, int] = {sp: 0 for sp in SPLIT_NAMES}
    for tid in common_ids:
        sp = task_to_split[tid]
        per_split_counts[sp] += 1

    flash_tasks = model_tasks.get("deepseek-flash", set())
    pairwise_with_flash = {
        m: len(flash_tasks & model_tasks[m]) for m in models_considered if m != "deepseek-flash"
    }
    universal_models = sorted(
        m for m in models_considered if all(model_source_tasks[m].get(src) for src in all_sources)
    )
    universal_ids = (
        sorted(set.intersection(*(model_tasks[m] for m in universal_models)))
        if universal_models
        else []
    )

    strict_common_intersection = {
        "models_considered": models_considered,
        "count": len(common_ids),
        "task_ids": common_ids,
        "per_split_counts": per_split_counts,
        "pairwise_with_flash": pairwise_with_flash,
        "universal_models": universal_models,
        "universal_intersection_count": len(universal_ids),
    }
    return coverage_matrix, strict_common_intersection


def _compute_search_swe_distribution(
    records: list[NormalizedBenchmarkRecord],
    rows: list[BenchmarkRow],
) -> dict[str, Any]:
    swe_trials = [r for r in records if r.source_benchmark == "search-swe"]
    swe_rows = [r for r in rows if r.source_benchmark == "search-swe"]
    if not swe_trials:
        return {"present": False, "total_tasks": 0, "total_trials": 0}

    passed_trials = sum(1 for r in swe_trials if r.passed)
    task_rates: dict[str, list[float]] = defaultdict(list)
    for row in swe_rows:
        task_rates[row.task_id].append(row.pass_rate)

    mean_row_rate = sum(r.pass_rate for r in swe_rows) / len(swe_rows)
    return {
        "present": True,
        "pass_threshold_score": 50.0,
        "total_tasks": len(task_rates),
        "total_trials": len(swe_trials),
        "passed_trials": passed_trials,
        "failed_trials": len(swe_trials) - passed_trials,
        "trial_pass_rate": round(passed_trials / len(swe_trials), 6),
        "total_rows": len(swe_rows),
        "rows_pass_rate_eq_1": sum(1 for r in swe_rows if r.pass_rate == 1.0),
        "rows_pass_rate_between_0_and_1": sum(1 for r in swe_rows if 0.0 < r.pass_rate < 1.0),
        "rows_pass_rate_eq_0": sum(1 for r in swe_rows if r.pass_rate == 0.0),
        "mean_row_pass_rate": round(mean_row_rate, 6),
        "tasks_with_any_pass": sum(1 for rates in task_rates.values() if any(rt > 0.0 for rt in rates)),
        "tasks_with_zero_pass": sum(1 for rates in task_rates.values() if all(rt == 0.0 for rt in rates)),
    }


def _rows_to_dataframe(rows: list[BenchmarkRow]) -> pd.DataFrame:
    df = pd.DataFrame([row.model_dump() for row in rows])
    float_cols = (
        "pass_rate",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "cost_usd",
        "latency_sec",
        "proxy_penalty_usd",
    )
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["n_trials"] = df["n_trials"].astype("int64")
    df["cost_is_lower_bound"] = df["cost_is_lower_bound"].astype("bool")
    df["is_proxy_mapping"] = df["is_proxy_mapping"].astype("bool")
    return df


def build_unified_dataset(
    normalized_dir: Path,
    pricing_table_path: Path,
    model_mapping_path: Path,
    out_parquet: Path,
    out_manifest: Path,
    seed: int = 42,
) -> DatasetSummary:
    """Fuse normalized JSONL files, resolve mappings & costs, and freeze grouped 4-way splits."""
    records = _load_all_normalized_records(normalized_dir)
    pricing_table = _load_pricing_table(pricing_table_path)
    mapping_table = _load_model_mapping(model_mapping_path)

    task_meta: dict[str, tuple[str, str]] = {}
    task_texts: dict[str, str] = {}
    for rec in records:
        if rec.task_id in task_meta:
            prev_src, prev_grp = task_meta[rec.task_id]
            if prev_src != rec.source_benchmark:
                raise ValueError(
                    f"Duplicate task_id {rec.task_id!r} across benchmarks: "
                    f"{prev_src!r} vs {rec.source_benchmark!r}"
                )
            if prev_grp != rec.group_key:
                raise ValueError(
                    f"Inconsistent group_key for task {rec.task_id!r}: {prev_grp!r} vs {rec.group_key!r}"
                )
        else:
            task_meta[rec.task_id] = (rec.source_benchmark, rec.group_key)
            task_texts[rec.task_id] = rec.task_text

    task_to_split = _grouped_four_way_split(task_meta, seed=seed)
    task_to_group = {tid: grp for tid, (_src, grp) in task_meta.items()}
    group_to_split = {
        grp: task_to_split[tid] for tid, (_src, grp) in sorted(task_meta.items())
    }

    grouped_trials: dict[
        tuple[str, str, str, str, str | None], list[NormalizedBenchmarkRecord]
    ] = defaultdict(list)
    for rec in records:
        key = (rec.source_benchmark, rec.task_id, rec.raw_model_id, rec.harness, rec.thinking)
        grouped_trials[key].append(rec)

    rows: list[BenchmarkRow] = []
    unmapped_raw_models: set[str] = set()
    seen_canonical_actions: dict[tuple[str, str, str | None], tuple[str, str]] = {}
    for (src, task_id, raw_model_id, harness, rec_thinking), group in sorted(
        grouped_trials.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3], item[0][4] or ""),
    ):
        canonical_model_id, resolved_thinking, is_proxy, proxy_penalty = _resolve_model_mapping(
            raw_model_id,
            harness,
            rec_thinking,
            mapping_table,
        )
        if canonical_model_id is None:
            unmapped_raw_models.add(raw_model_id)
        else:
            action_key = (task_id, canonical_model_id, resolved_thinking)
            prev_source = seen_canonical_actions.get(action_key)
            if prev_source is not None:
                raise ValueError(
                    f"Duplicate canonical mapping collision for (task_id={task_id!r}, "
                    f"canonical_model_id={canonical_model_id!r}, thinking={resolved_thinking!r}): "
                    f"{prev_source!r} vs {(raw_model_id, harness)!r}"
                )
            seen_canonical_actions[action_key] = (raw_model_id, harness)

        resolved_costs = [
            _resolve_trial_cost(rec, canonical_model_id, pricing_table) for rec in group
        ]
        valid_costs = [cost for cost, _src, _lb in resolved_costs if cost is not None]
        cost_usd = float(sum(valid_costs) / len(valid_costs)) if valid_costs else None
        cost_sources = {csrc for cost, csrc, _lb in resolved_costs if cost is not None}
        if not valid_costs:
            cost_source: CostSource = "missing"
        elif "derived_from_tokens" in cost_sources:
            cost_source = "derived_from_tokens"
        else:
            cost_source = "reported"

        agg_failure_type = _aggregate_failure_type(group)
        any_timeout_missing_or_zero = any(
            rec.failure_type == "timeout" and (rec.cost_usd is None or rec.cost_usd == 0.0)
            for rec in group
        )
        any_trial_lb = any(lb for _cost, _csrc, lb in resolved_costs)
        any_timeout = any(rec.failure_type == "timeout" for rec in group)
        cost_is_lower_bound = bool(
            agg_failure_type == "timeout"
            or any_timeout_missing_or_zero
            or any_trial_lb
            or (valid_costs and len(valid_costs) < len(group) and any_timeout)
        )

        n_trials = len(group)
        pass_rate = sum(1 for rec in group if rec.passed) / n_trials

        rows.append(
            BenchmarkRow(
                task_id=task_id,
                source_benchmark=src,
                group_key=group[0].group_key,
                task_text=group[0].task_text,
                raw_model_id=raw_model_id,
                canonical_model_id=canonical_model_id,
                harness=harness,
                thinking=resolved_thinking,
                n_trials=n_trials,
                pass_rate=pass_rate,
                failure_type=agg_failure_type,
                input_tokens=_mean_or_none(rec.input_tokens for rec in group),
                output_tokens=_mean_or_none(rec.output_tokens for rec in group),
                cached_tokens=_mean_or_none(rec.cached_tokens for rec in group),
                cost_usd=cost_usd,
                cost_source=cost_source,
                cost_is_lower_bound=cost_is_lower_bound,
                latency_sec=_mean_or_none(rec.latency_sec for rec in group),
                is_proxy_mapping=is_proxy,
                proxy_penalty_usd=proxy_penalty,
                split=task_to_split[task_id],
            )
        )

    out_pq_path = Path(out_parquet)
    out_pq_path.parent.mkdir(parents=True, exist_ok=True)
    df = _rows_to_dataframe(rows)
    df.to_parquet(out_pq_path, index=False)

    per_source_task_counts = dict(
        sorted(Counter(src for src, _grp in task_meta.values()).items())
    )
    task_to_source = {tid: src for tid, (src, _grp) in task_meta.items()}
    split_task_counts = {
        sp: sum(1 for v in task_to_split.values() if v == sp) for sp in SPLIT_NAMES
    }
    split_group_counts = {
        sp: sum(1 for v in group_to_split.values() if v == sp) for sp in SPLIT_NAMES
    }
    splits_payload = {
        sp: sorted(tid for tid, v in task_to_split.items() if v == sp) for sp in SPLIT_NAMES
    }
    coverage_matrix, strict_common_intersection = _compute_coverage_and_intersection(
        rows, task_to_split, task_to_source
    )
    swe_dist = _compute_search_swe_distribution(records, rows)
    non_empty_rate = (
        sum(1 for txt in task_texts.values() if txt.strip()) / len(task_texts)
        if task_texts
        else 0.0
    )
    payload_sha256 = _compute_manifest_payload_sha256(
        splits_payload, task_to_split, task_to_group, group_to_split
    )

    manifest_doc = {
        "schema_version": "1.0",
        "seed": seed,
        "target_ratios": SPLIT_RATIOS,
        "total_tasks": len(task_meta),
        "total_rows": len(rows),
        "non_empty_task_text_rate": non_empty_rate,
        "per_source_task_counts": per_source_task_counts,
        "split_task_counts": split_task_counts,
        "split_group_counts": split_group_counts,
        "splits": splits_payload,
        "task_to_split": dict(sorted(task_to_split.items())),
        "task_to_group": dict(sorted(task_to_group.items())),
        "group_to_split": dict(sorted(group_to_split.items())),
        "coverage_matrix": coverage_matrix,
        "strict_common_intersection": strict_common_intersection,
        "search_swe_score_distribution": swe_dist,
        "unmapped_raw_models": sorted(unmapped_raw_models),
        "payload_sha256": payload_sha256,
    }
    out_mf_path = Path(out_manifest)
    out_mf_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_mf_path.write_bytes(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    return DatasetSummary(
        total_tasks=len(task_meta),
        total_rows=len(rows),
        per_source_task_counts=per_source_task_counts,
        non_empty_task_text_rate=non_empty_rate,
        split_task_counts=split_task_counts,
        split_group_counts=split_group_counts,
        coverage_matrix=coverage_matrix,
        strict_common_intersection=strict_common_intersection,
        search_swe_score_distribution=swe_dist,
        unmapped_raw_models=sorted(unmapped_raw_models),
        manifest_sha256=manifest_sha256,
        out_parquet=out_pq_path,
        out_manifest=out_mf_path,
    )


def assert_no_split_leakage(
    task_ids: Iterable[str],
    manifest_path: Path,
    allowed_splits: set[str],
) -> None:
    """Fail fast if any task_id is unknown, outside allowed_splits, or manifest was tampered."""
    if not allowed_splits:
        raise ValueError("allowed_splits must be non-empty")
    unknown_splits = set(allowed_splits) - set(SPLIT_NAMES)
    if unknown_splits:
        raise ValueError(f"Unknown split names in allowed_splits: {sorted(unknown_splits)}")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    splits_raw = manifest.get("splits")
    task_to_split: dict[str, str] = manifest.get("task_to_split") or {}
    task_to_group: dict[str, str] = manifest.get("task_to_group") or {}
    group_to_split: dict[str, str] = manifest.get("group_to_split") or {}

    expected_sha = manifest.get("payload_sha256")
    if not isinstance(expected_sha, str) or not expected_sha.strip():
        raise ValueError("Manifest integrity check failed: missing or empty payload_sha256")
    if not isinstance(splits_raw, Mapping):
        raise ValueError("Manifest integrity check failed: missing or invalid splits mapping")

    actual_sha = _compute_manifest_payload_sha256(
        splits_raw, task_to_split, task_to_group, group_to_split
    )
    if actual_sha != expected_sha:
        raise ValueError(
            f"Manifest integrity check failed: expected {expected_sha}, got {actual_sha}"
        )

    reconstructed_from_splits: dict[str, str] = {}
    for split_name, tids in splits_raw.items():
        if split_name not in SPLIT_NAMES or not isinstance(tids, list):
            raise ValueError(
                f"Manifest integrity check failed: invalid split entry {split_name!r}"
            )
        for tid in tids:
            if not isinstance(tid, str) or tid in reconstructed_from_splits:
                raise ValueError(
                    f"Manifest integrity check failed: duplicate or invalid task_id {tid!r} in splits"
                )
            reconstructed_from_splits[tid] = split_name
    if reconstructed_from_splits != task_to_split:
        raise ValueError(
            "Manifest integrity check failed: splits lists do not match task_to_split"
        )

    for task_id in task_ids:
        split = task_to_split.get(task_id)
        if split is None:
            raise ValueError(
                f"Split leakage check failed: task_id {task_id!r} not found in manifest"
            )
        if split not in allowed_splits:
            raise ValueError(
                f"Split leakage detected: task_id {task_id!r} belongs to split {split!r}, "
                f"allowed={sorted(allowed_splits)}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-all", action="store_true")
    parser.add_argument("--sources", nargs="*", default=None)
    parser.add_argument("--benchmark-data-dir", type=Path, default=Path("benchmark-data"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--normalized-dir", type=Path, default=None)
    parser.add_argument("--pricing", type=Path, default=Path("data/pricing_table.json"))
    parser.add_argument("--mapping", type=Path, default=Path("data/model_mapping.json"))
    parser.add_argument(
        "--out-parquet",
        type=Path,
        default=Path("data/processed/benchmark_results.parquet"),
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("data/dataset_split_manifest.json"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.fetch_all:
        run_all_benchmark_adapters(
            benchmark_data_dir=args.benchmark_data_dir,
            raw_dir=args.raw_dir,
            sources=args.sources,
        )

    normalized_dir = args.normalized_dir or (args.raw_dir / "normalized")
    summary = build_unified_dataset(
        normalized_dir=normalized_dir,
        pricing_table_path=args.pricing,
        model_mapping_path=args.mapping,
        out_parquet=args.out_parquet,
        out_manifest=args.out_manifest,
        seed=args.seed,
    )
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
