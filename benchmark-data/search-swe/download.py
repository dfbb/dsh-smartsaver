"""Download Search-SWE task descriptions and per-trial leaderboard scores (no corpora/images)."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline.ingest.guards import DEFAULT_MAX_DOWNLOAD_BYTES, DownloadGuard  # noqa: E402

GH_RAW_BASE = "https://raw.githubusercontent.com/VectorSpaceLab/Search-SWE/main"
RESULTS_URL = "https://search-swe.github.io/leaderboard/results.json"


def _download_task_metadata(guard: DownloadGuard, task_name: str) -> None:
    guard.download_file(
        f"{GH_RAW_BASE}/tasks/{task_name}/instruction.md",
        Path("tasks") / task_name / "instruction.md",
    )
    guard.download_file(
        f"{GH_RAW_BASE}/tasks/{task_name}/task.toml",
        Path("tasks") / task_name / "task.toml",
    )


def download(
    out_dir: Path,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    *,
    client: httpx.Client | None = None,
    workers: int = 8,
) -> dict[str, int]:
    """Fetch Search-SWE results.json and task instruction.md + task.toml (skipping corpora)."""
    with DownloadGuard(out_dir=out_dir, max_bytes=max_bytes, client=client) as guard:
        results_path = guard.download_file(RESULTS_URL, Path("results.json"))
        results = json.loads(results_path.read_text(encoding="utf-8"))
        tasks = results.get("tasks", [])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_download_task_metadata, guard, str(t["name"])) for t in tasks]
            for fut in as_completed(futures):
                fut.result()

        return {
            "tasks": len(tasks),
            "trials": len(results.get("trials", [])),
            "bytes_downloaded": guard.used_bytes,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_DOWNLOAD_BYTES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    summary = download(out_dir=args.out_dir, max_bytes=args.max_bytes, workers=args.workers)
    print(json.dumps({"source": "search-swe", **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
