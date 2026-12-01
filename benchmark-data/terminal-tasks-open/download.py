"""Download Terminal Tasks Open task descriptions, trials.csv, and per-trial result.json."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline.ingest.guards import DEFAULT_MAX_DOWNLOAD_BYTES, DownloadGuard  # noqa: E402

TASKS_HF_BASE = "https://huggingface.co/datasets/VettoAI/terminal-tasks-open/resolve/main"
TRIALS_HF_BASE = "https://huggingface.co/datasets/VettoAI/terminal-tasks-open-trials/resolve/main"


def download(
    out_dir: Path,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    *,
    client: httpx.Client | None = None,
    workers: int = 4,
    skip_existing: bool = True,
) -> dict[str, int]:
    """Fetch Terminal Tasks Open registry, instructions, trials.csv, and trial result.json files."""
    with DownloadGuard(out_dir=out_dir, max_bytes=max_bytes, client=client) as guard:
        reg_path = guard.download_file(
            f"{TASKS_HF_BASE}/registry.json", Path("registry.json"), skip_existing=skip_existing
        )
        reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
        tasks = reg_data[0]["tasks"] if isinstance(reg_data, list) else reg_data["tasks"]

        csv_path = guard.download_file(
            f"{TRIALS_HF_BASE}/trials.csv", Path("trials.csv"), skip_existing=skip_existing
        )
        csv_rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
        trial_paths = sorted({row["path"].strip("/") for row in csv_rows if row.get("path")})

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for task_entry in tasks:
                task_name = task_entry["name"]
                task_rel = task_entry.get("path", f"tasks/{task_name}").strip("/")
                futures.append(
                    pool.submit(
                        guard.download_file,
                        f"{TASKS_HF_BASE}/{task_rel}/instruction.md",
                        Path("tasks") / task_name / "instruction.md",
                        skip_existing=skip_existing,
                    )
                )
                futures.append(
                    pool.submit(
                        guard.download_file,
                        f"{TASKS_HF_BASE}/{task_rel}/task.toml",
                        Path("tasks") / task_name / "task.toml",
                        skip_existing=skip_existing,
                    )
                )
            for rel_trial_dir in trial_paths:
                rel_result = Path(rel_trial_dir) / "result.json"
                futures.append(
                    pool.submit(
                        guard.download_file,
                        f"{TRIALS_HF_BASE}/{rel_trial_dir}/result.json",
                        rel_result,
                        skip_existing=skip_existing,
                    )
                )
            for fut in as_completed(futures):
                fut.result()

        return {
            "tasks": len(tasks),
            "trials": len(trial_paths),
            "bytes_downloaded": guard.used_bytes,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_DOWNLOAD_BYTES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    summary = download(out_dir=args.out_dir, max_bytes=args.max_bytes, workers=args.workers)
    print(json.dumps({"source": "terminal-tasks-open", **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
