"""Convert raw Terminal-Bench 4.1 downloads into NormalizedBenchmarkRecord JSONL."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline.ingest.schema import (  # noqa: E402
    NormalizedBenchmarkRecord,
    normalize_failure_type,
    normalize_thinking,
    parse_iso_duration_sec,
    slugify_group_part,
    write_normalized_jsonl,
)

SOURCE_BENCHMARK = "terminal-bench-4.1"


def _load_task_texts_and_categories(raw_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    registry = json.loads((raw_dir / "registry.json").read_text(encoding="utf-8"))
    entries = registry[0]["tasks"] if isinstance(registry, list) else registry["tasks"]
    texts: dict[str, str] = {}
    categories: dict[str, str] = {}
    for entry in entries:
        task_id = entry["name"]
        tdir = raw_dir / "tasks" / task_id
        inst_path = tdir / "instruction.md"
        toml_path = tdir / "task.toml"
        text = inst_path.read_text(encoding="utf-8").strip() if inst_path.is_file() else ""
        if toml_path.is_file():
            parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            cat = (parsed.get("metadata") or {}).get("category")
            if isinstance(cat, str) and cat.strip():
                categories[task_id] = cat.strip()
            if not text:
                desc = (parsed.get("task") or {}).get("description")
                if isinstance(desc, str):
                    text = desc.strip()
        if text:
            texts[task_id] = text
    return texts, categories


def _sum_trial_model_usage(
    trial_models: list[dict] | None,
) -> tuple[int | None, int | None, int | None, float | None]:
    if not trial_models:
        return None, None, None, None
    in_vals = [m["n_input_tokens"] for m in trial_models if m.get("n_input_tokens") is not None]
    out_vals = [m["n_output_tokens"] for m in trial_models if m.get("n_output_tokens") is not None]
    cache_vals = [m["n_cache_tokens"] for m in trial_models if m.get("n_cache_tokens") is not None]
    cost_vals = [m["cost_usd"] for m in trial_models if m.get("cost_usd") is not None]
    return (
        int(sum(in_vals)) if in_vals else None,
        int(sum(out_vals)) if out_vals else None,
        int(sum(cache_vals)) if cache_vals else None,
        float(sum(cost_vals)) if cost_vals else None,
    )


def _split_display_label(display: str) -> tuple[str, str]:
    if " / " in display:
        model_part, agent_part = display.split(" / ", 1)
        return model_part.strip(), agent_part.strip()
    return display.strip(), "unknown"


def convert(raw_dir: Path, out_jsonl: Path) -> int:
    """Convert raw Terminal-Bench 4.1 artifacts to normalized JSONL and return record count."""
    task_texts, toml_categories = _load_task_texts_and_categories(raw_dir)
    waffle = json.loads((raw_dir / "waffle.json").read_text(encoding="utf-8"))

    lb_rows_by_prefix: dict[str, dict] = {}
    lb_path = raw_dir / "leaderboard.json"
    if lb_path.is_file():
        lb_data = json.loads(lb_path.read_text(encoding="utf-8"))
        for row in lb_data.get("rows", []):
            row_id = str(row.get("id") or "")
            if row_id:
                lb_rows_by_prefix[row_id[:8]] = row

    trials_by_id: dict[str, dict] = {}
    jobs_dir = raw_dir / "jobs"
    if jobs_dir.is_dir():
        for job_file in sorted(jobs_dir.glob("*.json")):
            job_rows = json.loads(job_file.read_text(encoding="utf-8"))
            for row in job_rows:
                tid = row.get("id")
                if tid:
                    trials_by_id[str(tid)] = row

    records: list[NormalizedBenchmarkRecord] = []
    for dom in waffle.get("doms", []):
        dom_name = str(dom.get("name") or "")
        for task_entry in dom.get("tasks", []):
            task_id = str(task_entry["task"])
            task_text = task_texts.get(task_id)
            if not task_text:
                raise ValueError(f"Missing task instruction text for {SOURCE_BENCHMARK}:{task_id}")
            family = slugify_group_part(dom_name or toml_categories.get(task_id), fallback=task_id)
            group_key = f"{SOURCE_BENCHMARK}:{family}"

            for ts_entry in task_entry.get("ts", []):
                trial_id = str(ts_entry.get("id") or "")
                if not trial_id:
                    continue
                detail = trials_by_id.get(trial_id) or {}
                lb_row = lb_rows_by_prefix.get(str(ts_entry.get("r") or "")) or {}
                lb_meta = lb_row.get("metadata") or {}

                disp_model, disp_agent = _split_display_label(str(ts_entry.get("m") or ""))
                raw_model_id = (
                    (lb_meta.get("model_display") or {}).get("label")
                    or detail.get("agent_model")
                    or disp_model
                )
                harness = (
                    (lb_meta.get("agent_display") or {}).get("label")
                    or detail.get("agent_name")
                    or disp_agent
                )
                agent_kwargs = detail.get("agent_kwargs") or {}
                thinking = normalize_thinking(
                    lb_meta.get("reasoning_effort")
                    or agent_kwargs.get("reasoning_effort")
                    or agent_kwargs.get("fusion_tier")
                )

                rewards = detail.get("rewards") if isinstance(detail.get("rewards"), dict) else None
                if rewards is not None and rewards.get("reward") is not None:
                    passed = float(rewards["reward"]) > 0
                else:
                    passed = ts_entry.get("o") == "p"

                exc_reason = detail.get("exception_type") or ts_entry.get("e")
                is_timeout = ts_entry.get("o") == "to" or (
                    exc_reason is not None and "timeout" in str(exc_reason).lower()
                )
                failure_type = normalize_failure_type(
                    passed,
                    str(exc_reason) if exc_reason else None,
                    is_timeout=is_timeout,
                )

                in_tok, out_tok, cache_tok, cost_usd = _sum_trial_model_usage(
                    detail.get("trial_model")
                )
                latency_sec = parse_iso_duration_sec(
                    detail.get("agent_execution_started_at") or detail.get("started_at"),
                    detail.get("agent_execution_finished_at") or detail.get("finished_at"),
                )

                records.append(
                    NormalizedBenchmarkRecord(
                        task_id=task_id,
                        source_benchmark=SOURCE_BENCHMARK,
                        group_key=group_key,
                        task_text=task_text,
                        raw_model_id=str(raw_model_id),
                        harness=str(harness),
                        thinking=thinking,
                        trial_id=trial_id,
                        passed=passed,
                        failure_type=failure_type,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cached_tokens=cache_tok,
                        cost_usd=cost_usd,
                        latency_sec=latency_sec,
                    )
                )

    return write_normalized_jsonl(records, out_jsonl)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    args = parser.parse_args(argv)
    count = convert(raw_dir=args.raw_dir, out_jsonl=args.out_jsonl)
    print(json.dumps({"source": SOURCE_BENCHMARK, "records": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
