"""Convert raw MaxxBench downloads into NormalizedBenchmarkRecord JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline.ingest.schema import (  # noqa: E402
    NormalizedBenchmarkRecord,
    normalize_failure_type,
    normalize_thinking,
    slugify_group_part,
    write_normalized_jsonl,
)

SOURCE_BENCHMARK = "maxxbench"
DEFAULT_HARNESS = "mini-swe-agent"


def convert(raw_dir: Path, out_jsonl: Path) -> int:
    """Convert raw MaxxBench manifest, task instructions, and TaskEvidence JSON to JSONL."""
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    records: list[NormalizedBenchmarkRecord] = []

    for task_meta in manifest.get("tasks", []):
        task_id = str(task_meta["task_id"])
        inst_path = raw_dir / "tasks" / task_id / "instruction.md"
        task_text = inst_path.read_text(encoding="utf-8").strip() if inst_path.is_file() else ""
        if not task_text:
            raise ValueError(f"Missing task instruction text for {SOURCE_BENCHMARK}:{task_id}")

        trials_path = raw_dir / "trials" / f"{task_id}.json"
        evidence = json.loads(trials_path.read_text(encoding="utf-8"))
        ev_task = evidence.get("task") or {}
        repo = ev_task.get("repository") or task_meta.get("repository_url") or task_id
        group_key = f"{SOURCE_BENCHMARK}:{slugify_group_part(str(repo), fallback=task_id)}"

        models_by_id = {
            str(m["id"]): m for m in evidence.get("models", []) if isinstance(m, dict) and m.get("id")
        }

        for run in evidence.get("runs", []):
            model_id_key = str(run.get("modelId") or "")
            model_meta = models_by_id.get(model_id_key) or {}
            raw_model_id = str(model_meta.get("name") or model_id_key)
            thinking = normalize_thinking(model_meta.get("effort"))
            harness = str(run.get("agent") or DEFAULT_HARNESS)
            trial_id = str(run["id"])

            passed = run.get("outcome") == "passed"
            grade = run.get("grade") or {}
            exc_type = grade.get("exceptionType")
            is_timeout = bool(grade.get("timeoutScoredAsFailure")) or (
                exc_type is not None and "timeout" in str(exc_type).lower()
            )
            failure_type = normalize_failure_type(
                passed,
                str(exc_type) if exc_type else None,
                is_timeout=is_timeout,
            )

            raw_cost = run.get("cost")
            cost_usd = float(raw_cost) if raw_cost is not None else None
            raw_out = run.get("outputTokens")
            output_tokens = int(raw_out) if raw_out is not None else None

            records.append(
                NormalizedBenchmarkRecord(
                    task_id=task_id,
                    source_benchmark=SOURCE_BENCHMARK,
                    group_key=group_key,
                    task_text=task_text,
                    raw_model_id=raw_model_id,
                    harness=harness,
                    thinking=thinking,
                    trial_id=trial_id,
                    passed=passed,
                    failure_type=failure_type,
                    input_tokens=None,
                    output_tokens=output_tokens,
                    cached_tokens=None,
                    cost_usd=cost_usd,
                    latency_sec=None,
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
