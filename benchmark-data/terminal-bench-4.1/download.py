"""Download Terminal-Bench 4.1 task descriptions and per-trial evaluation records."""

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

HF_BASE = "https://huggingface.co/datasets/harborframework/terminal-bench/resolve/v4.1.0"
WAFFLE_URL = "https://www.tbench.ai/api/waffle?version=4.1"
LEADERBOARD_READ_URL = "https://ofhuhcpkvzjlejydnvyd.supabase.co/functions/v1/leaderboard-read"
SUPABASE_TRIAL_URL = "https://ofhuhcpkvzjlejydnvyd.supabase.co/rest/v1/trial"
SUPABASE_PUBLISHABLE_KEY = "sb_publishable_Z-vuQbpvpG-PStjbh4yE0Q_e-d3MTIH"
TRIAL_SELECT = (
    "id,job_id,task_name,trial_name,rewards,exception_type,status,"
    "started_at,finished_at,agent_execution_started_at,agent_execution_finished_at,"
    "agent_name:config->agent->>name,agent_model:config->agent->>model_name,"
    "agent_kwargs:config->agent->kwargs,"
    "trial_model(n_input_tokens,n_output_tokens,n_cache_tokens,cost_usd)"
)


def _fetch_job_trials(guard: DownloadGuard, job_id: str, page_size: int = 1000) -> Path:
    headers = {
        "apikey": SUPABASE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {SUPABASE_PUBLISHABLE_KEY}",
    }
    all_rows: list[dict] = []
    offset = 0
    dest_rel = Path("jobs") / f"{job_id}.json"
    while True:
        url = (
            f"{SUPABASE_TRIAL_URL}?job_id=eq.{job_id}"
            f"&select={TRIAL_SELECT}&limit={page_size}&offset={offset}"
        )
        raw = guard.fetch_bytes(
            url,
            dest_relpath=dest_rel,
            headers=headers,
            allow_api_endpoint=True,
        )
        batch = json.loads(raw.decode("utf-8"))
        if not isinstance(batch, list):
            raise ValueError(f"Unexpected trial response for job {job_id}: {type(batch)}")
        all_rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return guard.write_bytes(dest_rel, json.dumps(all_rows).encode("utf-8"))


def download(
    out_dir: Path,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    *,
    client: httpx.Client | None = None,
    workers: int = 8,
) -> dict[str, int]:
    """Fetch Terminal-Bench 4.1 task metadata, waffle outcomes, leaderboard, and job trials."""
    with DownloadGuard(out_dir=out_dir, max_bytes=max_bytes, client=client) as guard:
        registry_path = guard.download_file(f"{HF_BASE}/registry.json", Path("registry.json"))
        registry_data = json.loads(registry_path.read_text(encoding="utf-8"))
        tasks = registry_data[0]["tasks"] if isinstance(registry_data, list) else registry_data["tasks"]

        waffle_path = guard.download_file(
            WAFFLE_URL,
            Path("waffle.json"),
            allow_api_endpoint=True,
        )
        waffle_data = json.loads(waffle_path.read_text(encoding="utf-8"))

        guard.download_file(
            LEADERBOARD_READ_URL,
            Path("leaderboard.json"),
            method="POST",
            json_body={"package": "terminal-bench/terminal-bench", "name": "4-1-0"},
            allow_api_endpoint=True,
        )

        jobs = [str(j) for j in waffle_data.get("jobs", [])]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for task_entry in tasks:
                task_name = task_entry["name"]
                task_rel = task_entry.get("path", f"tasks/{task_name}").strip("/")
                futures.append(
                    pool.submit(
                        guard.download_file,
                        f"{HF_BASE}/{task_rel}/instruction.md",
                        Path("tasks") / task_name / "instruction.md",
                    )
                )
                futures.append(
                    pool.submit(
                        guard.download_file,
                        f"{HF_BASE}/{task_rel}/task.toml",
                        Path("tasks") / task_name / "task.toml",
                    )
                )
            for job_id in jobs:
                futures.append(pool.submit(_fetch_job_trials, guard, job_id))

            for fut in as_completed(futures):
                fut.result()

        return {
            "tasks": len(tasks),
            "jobs": len(jobs),
            "bytes_downloaded": guard.used_bytes,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_DOWNLOAD_BYTES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    summary = download(out_dir=args.out_dir, max_bytes=args.max_bytes, workers=args.workers)
    print(json.dumps({"source": "terminal-bench-4.1", **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
