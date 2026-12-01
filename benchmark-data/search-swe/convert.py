"""Convert raw Search-SWE downloads into NormalizedBenchmarkRecord JSONL."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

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

SOURCE_BENCHMARK = "search-swe"
PASS_SCORE_THRESHOLD = 50.0


def _load_task_metadata(raw_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    texts: dict[str, str] = {}
    families: dict[str, str] = {}
    tasks_dir = raw_dir / "tasks"
    if not tasks_dir.is_dir():
        return texts, families

    for tdir in sorted(tasks_dir.iterdir()):
        if not tdir.is_dir():
            continue
        task_id = tdir.name
        inst_path = tdir / "instruction.md"
        toml_path = tdir / "task.toml"
        text = inst_path.read_text(encoding="utf-8").strip() if inst_path.is_file() else ""
        dataset_label: str | None = None
        if toml_path.is_file():
            parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            meta = parsed.get("metadata") or {}
            raw_ds = meta.get("dataset")
            if isinstance(raw_ds, str) and raw_ds.strip():
                dataset_label = raw_ds.split(",", 1)[0].strip()[:48]
            if not text:
                desc = (parsed.get("task") or {}).get("description")
                if isinstance(desc, str):
                    text = desc.strip()
        if text:
            texts[task_id] = text
        families[task_id] = slugify_group_part(
            dataset_label,
            fallback=task_id.removesuffix("-vectorless"),
        )
    return texts, families


def _determine_passed(trial: dict[str, Any]) -> bool:
    reward = trial.get("reward")
    if isinstance(reward, dict) and reward.get("quality_gate_passed") is False:
        return False
    score = trial.get("score")
    if score is not None:
        return float(score) >= PASS_SCORE_THRESHOLD
    if isinstance(reward, (int, float)):
        return float(reward) >= 0.5
    if isinstance(reward, dict) and reward.get("reward") is not None:
        return float(reward["reward"]) >= 0.5
    return False


def convert(raw_dir: Path, out_jsonl: Path) -> int:
    """Convert raw Search-SWE results.json and task descriptions to normalized JSONL."""
    task_texts, task_families = _load_task_metadata(raw_dir)
    results = json.loads((raw_dir / "results.json").read_text(encoding="utf-8"))
    records: list[NormalizedBenchmarkRecord] = []

    for trial in results.get("trials", []):
        task_id = str(trial["task"])
        task_text = task_texts.get(task_id)
        if not task_text:
            raise ValueError(f"Missing task instruction text for {SOURCE_BENCHMARK}:{task_id}")
        family = task_families.get(task_id) or slugify_group_part(
            None, fallback=task_id.removesuffix("-vectorless")
        )
        group_key = f"{SOURCE_BENCHMARK}:{family}"

        cfg = trial.get("configuration") or {}
        raw_model_id = str(cfg.get("model") or trial.get("entry") or "unknown")
        harness = str(cfg.get("agent") or "unknown")
        thinking = normalize_thinking(cfg.get("effort"))
        trial_id = str(trial["id"])

        passed = _determine_passed(trial)
        status = str(trial.get("agent_status") or "")
        failure_type = normalize_failure_type(
            passed,
            status,
            is_timeout="timeout" in status.lower(),
        )

        tokens = trial.get("tokens") or {}
        in_tok = int(tokens["input_tokens"]) if tokens.get("input_tokens") is not None else None
        out_tok = int(tokens["output_tokens"]) if tokens.get("output_tokens") is not None else None
        cache_tok = (
            int(tokens["cached_input_tokens"])
            if tokens.get("cached_input_tokens") is not None
            else None
        )
        raw_cost = trial.get("cost_usd")
        cost_usd = float(raw_cost) if raw_cost is not None else None
        raw_sec = trial.get("agent_seconds")
        latency_sec = float(raw_sec) if raw_sec is not None else None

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
