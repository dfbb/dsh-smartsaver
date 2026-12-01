"""Convert raw Terminal Tasks Open downloads into NormalizedBenchmarkRecord JSONL."""

from __future__ import annotations

import argparse
import csv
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

SOURCE_BENCHMARK = "terminal-tasks-open"


def _load_task_texts_and_families(raw_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    registry = json.loads((raw_dir / "registry.json").read_text(encoding="utf-8"))
    entries = registry[0]["tasks"] if isinstance(registry, list) else registry["tasks"]
    texts: dict[str, str] = {}
    families: dict[str, str] = {}
    for entry in entries:
        task_id = str(entry["name"])
        tdir = raw_dir / "tasks" / task_id
        inst_path = tdir / "instruction.md"
        toml_path = tdir / "task.toml"
        text = inst_path.read_text(encoding="utf-8").strip() if inst_path.is_file() else ""
        cat: str | None = None
        if toml_path.is_file():
            parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            meta = parsed.get("metadata") or {}
            raw_cat = meta.get("category") or meta.get("subcategory")
            if isinstance(raw_cat, str) and raw_cat.strip():
                cat = raw_cat.strip()
            if not text:
                desc = (parsed.get("task") or {}).get("description")
                if isinstance(desc, str):
                    text = desc.strip()
        if text:
            texts[task_id] = text
        families[task_id] = slugify_group_part(cat, fallback=task_id)
    return texts, families


def convert(raw_dir: Path, out_jsonl: Path) -> int:
    """Convert raw Terminal Tasks Open trials.csv + result.json into normalized JSONL."""
    task_texts, task_families = _load_task_texts_and_families(raw_dir)
    records: list[NormalizedBenchmarkRecord] = []

    with (raw_dir / "trials.csv").open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            task_id = str(row["task"]).strip()
            task_text = task_texts.get(task_id)
            if not task_text:
                raise ValueError(f"Missing task instruction text for {SOURCE_BENCHMARK}:{task_id}")
            group_key = f"{SOURCE_BENCHMARK}:{task_families.get(task_id, task_id)}"

            rel_trial_dir = str(row.get("path") or "").strip("/")
            result_path = raw_dir / rel_trial_dir / "result.json" if rel_trial_dir else None
            result: dict = {}
            if result_path is not None and result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))

            verifier_reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get(
                "reward"
            )
            if verifier_reward is not None:
                passed = float(verifier_reward) > 0
            else:
                passed = float(row["reward"]) > 0

            exc_info = result.get("exception_info") or {}
            exc_type = exc_info.get("exception_type")
            failure_type = normalize_failure_type(
                passed,
                str(exc_type) if exc_type else None,
                is_timeout=exc_type is not None and "timeout" in str(exc_type).lower(),
            )

            agent_res = result.get("agent_result") or {}
            in_tok = (
                int(agent_res["n_input_tokens"])
                if agent_res.get("n_input_tokens") is not None
                else None
            )
            out_tok = (
                int(agent_res["n_output_tokens"])
                if agent_res.get("n_output_tokens") is not None
                else None
            )
            cache_tok = (
                int(agent_res["n_cache_tokens"])
                if agent_res.get("n_cache_tokens") is not None
                else None
            )
            raw_cost = agent_res.get("cost_usd")
            cost_usd = float(raw_cost) if raw_cost is not None else None

            agent_exec = result.get("agent_execution") or {}
            latency_sec = parse_iso_duration_sec(
                agent_exec.get("started_at") or result.get("started_at"),
                agent_exec.get("finished_at") or result.get("finished_at"),
            )

            records.append(
                NormalizedBenchmarkRecord(
                    task_id=task_id,
                    source_benchmark=SOURCE_BENCHMARK,
                    group_key=group_key,
                    task_text=task_text,
                    raw_model_id=str(row["model"]),
                    harness=str(row["agent"]),
                    thinking=normalize_thinking(row.get("reasoning")),
                    trial_id=str(row["trial"]),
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
