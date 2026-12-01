"""Build leak-proof P1 discovery diff packets from the unified P0 parquet and manifest."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from control_plane.privacy.redactor import redact_secrets
from offline.ingest.pipeline import assert_no_split_leakage

DEFAULT_MAX_TASK_CHARS = 2500


def _opt_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _opt_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _opt_bool(value: Any) -> bool | None:
    if value is None or pd.isna(value):
        return None
    return bool(value)


def _opt_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _trim_task_text(text: str, max_chars: int) -> tuple[str, bool, int]:
    """Redact credentials and trim overly long descriptions cleanly at a word/line boundary."""
    redacted, _ = redact_secrets(text.strip())
    orig_len = len(redacted)
    if max_chars <= 0 or orig_len <= max_chars:
        return redacted, False, orig_len

    prefix = redacted[:max_chars]
    split_pos = max(prefix.rfind("\n"), prefix.rfind(" "))
    if split_pos >= int(max_chars * 0.7):
        prefix = prefix[:split_pos]
    trimmed = prefix.rstrip() + "\n...[truncated]"
    return trimmed, True, orig_len


def _summarize_model_cell(row: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract per-model outcome metadata, preserving None for missing/NaN cells (never 0)."""
    if row is None:
        return {
            "pass_rate": None,
            "failure_type": None,
            "cost_usd": None,
            "thinking": None,
            "n_trials": None,
            "cost_is_lower_bound": None,
        }
    return {
        "pass_rate": _opt_float(row.get("pass_rate")),
        "failure_type": _opt_str(row.get("failure_type")),
        "cost_usd": _opt_float(row.get("cost_usd")),
        "thinking": _opt_str(row.get("thinking")),
        "n_trials": _opt_int(row.get("n_trials")),
        "cost_is_lower_bound": _opt_bool(row.get("cost_is_lower_bound")),
    }


def _compute_diff_priority(
    *,
    flash_rate: float | None,
    strong_rates: list[float],
    source_benchmark: str,
    group_size: int,
) -> tuple[float, dict[str, Any]]:
    """Score discovery tasks by Flash-vs-strong failure gap and cross-strong divergence."""
    best_strong = max(strong_rates) if strong_rates else None
    worst_strong = min(strong_rates) if strong_rates else None

    flash_vs_strong_gap = (
        round(max(0.0, best_strong - flash_rate), 6)
        if (flash_rate is not None and best_strong is not None)
        else None
    )
    flash_failed_strong_passed = bool(
        flash_rate is not None
        and best_strong is not None
        and flash_rate < 0.5
        and best_strong >= 0.5
    )
    strong_divergence = (
        round(best_strong - worst_strong, 6)
        if (best_strong is not None and worst_strong is not None and len(strong_rates) >= 2)
        else None
    )
    has_strong_divergence = bool(strong_divergence is not None and strong_divergence > 0.0)
    is_maxxbench_pair = source_benchmark == "maxxbench" and group_size >= 2

    score = (
        2.0 * (flash_vs_strong_gap or 0.0)
        + (1.0 if flash_failed_strong_passed else 0.0)
        + 1.2 * (strong_divergence or 0.0)
        + (0.4 if is_maxxbench_pair else 0.0)
        + (0.15 if (group_size >= 2 and not is_maxxbench_pair) else 0.0)
    )
    signals = {
        "flash_failed_strong_passed": flash_failed_strong_passed,
        "flash_vs_strong_gap": flash_vs_strong_gap,
        "strong_divergence": strong_divergence,
        "has_strong_divergence": has_strong_divergence,
    }
    return round(score, 6), signals


def _select_canonical_row_lookup(
    disc_df: pd.DataFrame,
    target_models: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Build deterministic (task_id, canonical_model_id) -> row lookup for discovery rows."""
    can_df = disc_df[disc_df["canonical_model_id"].isin(target_models)].copy()
    if can_df.empty:
        return {}
    can_df["_thinking_sort"] = can_df["thinking"].fillna("")
    can_df = can_df.sort_values(
        by=["task_id", "canonical_model_id", "_thinking_sort", "harness"],
        kind="mergesort",
    )
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for record in can_df.to_dict(orient="records"):
        key = (str(record["task_id"]), str(record["canonical_model_id"]))
        # Keep the highest pass_rate entry if multiple thinking variants exist for the same model.
        existing = lookup.get(key)
        if existing is None:
            lookup[key] = record
        else:
            prev_pr = _opt_float(existing.get("pass_rate"))
            cur_pr = _opt_float(record.get("pass_rate"))
            if cur_pr is not None and (prev_pr is None or cur_pr > prev_pr):
                lookup[key] = record
    return lookup


def build_discovery_diff_packet(
    parquet_path: Path,
    manifest_path: Path,
    flash_model: str,
    strong_models: list[str],
    out_packet: Path,
    *,
    max_task_chars: int = DEFAULT_MAX_TASK_CHARS,
) -> int:
    """Build a leak-proof discovery-only diff JSON packet ranked by cross-model contrast."""
    df = pd.read_parquet(parquet_path)
    required_cols = {"task_id", "split", "source_benchmark", "group_key", "task_text"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Parquet missing required columns: {sorted(missing_cols)}")

    disc_df = df[df["split"] == "discovery"]
    task_meta_df = (
        disc_df[["task_id", "source_benchmark", "group_key", "task_text"]]
        .drop_duplicates(subset=["task_id"])
        .sort_values("task_id")
    )
    selected_task_ids = [str(tid) for tid in task_meta_df["task_id"].tolist()]

    # Always verify manifest integrity and hard-assert zero non-discovery split leakage.
    assert_no_split_leakage(selected_task_ids, manifest_path, allowed_splits={"discovery"})

    if selected_task_ids:
        all_rows_for_selected = df[df["task_id"].isin(selected_task_ids)]
        if (all_rows_for_selected["split"] != "discovery").any():
            raise ValueError("Split leakage detected: selected discovery task_id appears in non-discovery rows")

    resolved_strong = [m for m in strong_models if m and m != flash_model]
    if not resolved_strong and "canonical_model_id" in disc_df.columns:
        resolved_strong = sorted(
            {
                str(m)
                for m in disc_df["canonical_model_id"].dropna().tolist()
                if str(m).strip() and str(m) != flash_model
            }
        )

    all_models = [flash_model, *resolved_strong]
    row_lookup = (
        _select_canonical_row_lookup(disc_df, all_models)
        if "canonical_model_id" in disc_df.columns
        else {}
    )

    group_counts = Counter(str(g) for g in task_meta_df["group_key"].tolist())
    per_source_counts = Counter(str(s) for s in task_meta_df["source_benchmark"].tolist())
    maxxbench_variant_groups = sorted(
        gk
        for gk, cnt in group_counts.items()
        if cnt >= 2 and gk.startswith("maxxbench:")
    )

    tasks_payload: list[dict[str, Any]] = []
    for meta in task_meta_df.to_dict(orient="records"):
        tid = str(meta["task_id"])
        source = str(meta["source_benchmark"])
        group_key = str(meta["group_key"])
        group_size = int(group_counts[group_key])
        trimmed_text, is_truncated, orig_chars = _trim_task_text(
            str(meta["task_text"]),
            max_task_chars,
        )

        models_map = {
            model_id: _summarize_model_cell(row_lookup.get((tid, model_id)))
            for model_id in all_models
        }
        flash_rate = models_map[flash_model]["pass_rate"]
        strong_rates = [
            models_map[m]["pass_rate"]
            for m in resolved_strong
            if models_map[m]["pass_rate"] is not None
        ]

        priority_score, diff_signals = _compute_diff_priority(
            flash_rate=flash_rate,
            strong_rates=strong_rates,
            source_benchmark=source,
            group_size=group_size,
        )

        tasks_payload.append(
            {
                "task_id": tid,
                "source_benchmark": source,
                "group_key": group_key,
                "group_size_in_discovery": group_size,
                "is_maxxbench_variant_pair": bool(source == "maxxbench" and group_size >= 2),
                "task_text": trimmed_text,
                "task_text_truncated": is_truncated,
                "task_text_original_chars": orig_chars,
                "priority_score": priority_score,
                "diff_signals": diff_signals,
                "models": models_map,
            }
        )

    tasks_payload.sort(
        key=lambda item: (
            -float(item["priority_score"]),
            str(item["source_benchmark"]),
            str(item["group_key"]),
            str(item["task_id"]),
        )
    )

    # Second defensive assertion right before disk output.
    assert_no_split_leakage(
        [str(t["task_id"]) for t in tasks_payload],
        manifest_path,
        allowed_splits={"discovery"},
    )

    packet_doc = {
        "schema_version": "1.0",
        "allowed_splits": ["discovery"],
        "flash_model": flash_model,
        "strong_models": resolved_strong,
        "task_count": len(tasks_payload),
        "per_source_counts": dict(sorted(per_source_counts.items())),
        "maxxbench_variant_groups": maxxbench_variant_groups,
        "tasks": tasks_payload,
    }
    out_path = Path(out_packet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(packet_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return len(tasks_payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/processed/benchmark_results.parquet"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/dataset_split_manifest.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/p1_discovery_diff.json"),
    )
    parser.add_argument("--flash-model", type=str, default="deepseek-flash")
    parser.add_argument(
        "--strong-models",
        type=str,
        default=None,
        help="Comma-separated canonical strong model IDs (defaults to all non-flash canonical models).",
    )
    parser.add_argument("--max-task-chars", type=int, default=DEFAULT_MAX_TASK_CHARS)
    args = parser.parse_args(argv)

    strong_models = (
        [m.strip() for m in args.strong_models.split(",") if m.strip()]
        if args.strong_models
        else []
    )
    count = build_discovery_diff_packet(
        parquet_path=args.parquet,
        manifest_path=args.manifest,
        flash_model=args.flash_model,
        strong_models=strong_models,
        out_packet=args.out,
        max_task_chars=args.max_task_chars,
    )
    print(f"Wrote {count} discovery-only tasks to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
