"""Download MaxxBench task descriptions and TaskEvidence per-trial scores."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline.ingest.guards import DEFAULT_MAX_DOWNLOAD_BYTES, DownloadGuard  # noqa: E402

GH_RAW_BASE = "https://raw.githubusercontent.com/unlap-labs/maxxbench/main"
UNLAP_TASK_BASE = "https://maxxbench.unlap.ai/data/tasks"

_ASTRO_ISLAND_RE = re.compile(
    r'<astro-island[^>]*component-url="[^"]*TaskEvidence[^"]*"[^>]*props="([^"]+)"'
)


def _unwrap_astro(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], int):
        tag, inner = value
        if tag == 0:
            if isinstance(inner, dict):
                return {k: _unwrap_astro(v) for k, v in inner.items()}
            if isinstance(inner, list):
                return [_unwrap_astro(v) for v in inner]
            return inner
        if tag == 1 and isinstance(inner, list):
            return [_unwrap_astro(v) for v in inner]
    if isinstance(value, dict):
        return {k: _unwrap_astro(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap_astro(v) for v in value]
    return value


def extract_task_evidence(html_text: str) -> dict[str, Any]:
    """Extract and unwrap TaskEvidence Astro island props from a MaxxBench task HTML page."""
    match = _ASTRO_ISLAND_RE.search(html_text)
    if match is None:
        raise ValueError("TaskEvidence astro-island props not found in MaxxBench task page")
    raw_props = json.loads(html.unescape(match.group(1)))
    return {k: _unwrap_astro(v) for k, v in raw_props.items()}


def _download_task_bundle(guard: DownloadGuard, task_id: str) -> None:
    guard.download_file(
        f"{GH_RAW_BASE}/tasks/{task_id}/instruction.md",
        Path("tasks") / task_id / "instruction.md",
    )
    guard.download_file(
        f"{GH_RAW_BASE}/tasks/{task_id}/task.toml",
        Path("tasks") / task_id / "task.toml",
    )
    trials_rel = Path("trials") / f"{task_id}.json"
    html_bytes = guard.fetch_bytes(
        f"{UNLAP_TASK_BASE}/{task_id}/",
        dest_relpath=trials_rel,
        allow_html_metadata=True,
    )
    evidence = extract_task_evidence(html_bytes.decode("utf-8"))
    guard.write_bytes(trials_rel, json.dumps(evidence).encode("utf-8"))


def download(
    out_dir: Path,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    *,
    client: httpx.Client | None = None,
    workers: int = 8,
) -> dict[str, int]:
    """Fetch MaxxBench 89-task manifest, instructions, task.toml, and TaskEvidence trial JSON."""
    with DownloadGuard(out_dir=out_dir, max_bytes=max_bytes, client=client) as guard:
        manifest_path = guard.download_file(
            f"{GH_RAW_BASE}/tasks/manifest.json",
            Path("manifest.json"),
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tasks = manifest["tasks"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_download_task_bundle, guard, t["task_id"]) for t in tasks]
            for fut in as_completed(futures):
                fut.result()

        return {
            "tasks": len(tasks),
            "bytes_downloaded": guard.used_bytes,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_DOWNLOAD_BYTES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    summary = download(out_dir=args.out_dir, max_bytes=args.max_bytes, workers=args.workers)
    print(json.dumps({"source": "maxxbench", **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
