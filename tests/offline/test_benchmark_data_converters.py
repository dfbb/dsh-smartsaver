from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import httpx
import pytest

from offline.ingest.guards import DownloadGuard, DownloadGuardError
from offline.ingest.schema import (
    BenchmarkRow,
    NormalizedBenchmarkRecord,
    deduplicate_records,
    normalize_failure_type,
)

SOURCES = ["terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open"]


def _load_script_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_source_specific_fixture(source: str, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)

    if source == "terminal-bench-4.1":
        (raw_dir / "registry.json").write_text(
            json.dumps(
                [
                    {
                        "name": "terminal-bench",
                        "version": "4.1.0",
                        "tasks": [
                            {"name": "shadow-relay", "path": "tasks/shadow-relay"},
                            {"name": "kv-live-surgery", "path": "tasks/kv-live-surgery"},
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        for task_id, cat in [("shadow-relay", "Security"), ("kv-live-surgery", "Systems")]:
            tdir = raw_dir / "tasks" / task_id
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "instruction.md").write_text(f"Solve {task_id} cleanly.", encoding="utf-8")
            (tdir / "task.toml").write_text(
                f'[task]\nname = "terminal-bench/{task_id}"\n[metadata]\ncategory = "{cat}"\n',
                encoding="utf-8",
            )
        (raw_dir / "leaderboard.json").write_text(
            json.dumps(
                {
                    "rows": [
                        {
                            "id": "9ab09ca7-525a-4724-8d34-ba3510f13591",
                            "metadata": {
                                "agent_display": {"label": "Claude Code"},
                                "model_display": {"label": "Claude Opus 5.5"},
                                "reasoning_effort": "max",
                            },
                        },
                        {
                            "id": "11223344-aaaa-bbbb-cccc-ddddeeeeffff",
                            "metadata": {
                                "agent_display": {"label": "Claude Code"},
                                "model_display": {"label": "DeepSeek V4.1 Flash"},
                                "reasoning_effort": "none",
                            },
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        (raw_dir / "waffle.json").write_text(
            json.dumps(
                {
                    "jobs": ["job-1", "job-2"],
                    "doms": [
                        {
                            "name": "Security",
                            "tasks": [
                                {
                                    "task": "shadow-relay",
                                    "ts": [
                                        {
                                            "o": "p",
                                            "m": "Claude Opus 5.5 / Claude Code",
                                            "r": "9ab09ca7",
                                            "id": "trial-tb-1",
                                            "j": "job-1",
                                            "e": None,
                                        },
                                        # Duplicate trial_id for dedup test
                                        {
                                            "o": "p",
                                            "m": "Claude Opus 5.5 / Claude Code",
                                            "r": "9ab09ca7",
                                            "id": "trial-tb-1",
                                            "j": "job-1",
                                            "e": None,
                                        },
                                    ],
                                }
                            ],
                        },
                        {
                            "name": "Systems",
                            "tasks": [
                                {
                                    "task": "kv-live-surgery",
                                    "ts": [
                                        {
                                            "o": "to",
                                            "m": "DeepSeek V4.1 Flash / Claude Code",
                                            "r": "11223344",
                                            "id": "trial-tb-2",
                                            "j": "job-2",
                                            "e": "AgentTimeoutError",
                                        }
                                    ],
                                }
                            ],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        jobs_dir = raw_dir / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        (jobs_dir / "job-1.json").write_text(
            json.dumps(
                [
                    {
                        "id": "trial-tb-1",
                        "job_id": "job-1",
                        "task_name": "terminal-bench/shadow-relay",
                        "trial_name": "shadow-relay__1",
                        "rewards": {"reward": 1.0},
                        "exception_type": None,
                        "status": "completed",
                        "started_at": "2026-11-13T21:55:00+00:00",
                        "finished_at": "2026-11-13T21:56:00+00:00",
                        "agent_execution_started_at": "2026-11-13T21:55:10+00:00",
                        "agent_execution_finished_at": "2026-11-13T21:55:50+00:00",
                        "agent_name": "claude-code",
                        "agent_model": "anthropic/claude-opus-5-5",
                        "agent_kwargs": {"reasoning_effort": "max"},
                        "trial_model": [
                            {
                                "n_input_tokens": 12000,
                                "n_output_tokens": 2500,
                                "n_cache_tokens": 8000,
                                "cost_usd": 0.42,
                            }
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        (jobs_dir / "job-2.json").write_text(
            json.dumps(
                [
                    {
                        "id": "trial-tb-2",
                        "job_id": "job-2",
                        "task_name": "terminal-bench/kv-live-surgery",
                        "trial_name": "kv-live-surgery__1",
                        "rewards": {"reward": 0.0},
                        "exception_type": "AgentTimeoutError",
                        "status": "completed",
                        "started_at": "2026-11-13T21:00:00+00:00",
                        "finished_at": "2026-11-13T21:10:00+00:00",
                        "agent_execution_started_at": "2026-11-13T21:00:05+00:00",
                        "agent_execution_finished_at": "2026-11-13T21:10:05+00:00",
                        "agent_name": "claude-code",
                        "agent_model": "deepseek/deepseek-v4-1-flash-1017",
                        "agent_kwargs": {},
                        "trial_model": [],  # Missing cost must remain None
                    }
                ]
            ),
            encoding="utf-8",
        )
        return

    if source == "maxxbench":
        (raw_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "task_count": 2,
                    "tasks": [
                        {
                            "task_id": "abs-module-cache-flags",
                            "title": "Harden module cache flags",
                            "repository_url": "https://github.com/abs-lang/abs",
                            "language": "go",
                        },
                        {
                            "task_id": "abs-stepped-slices",
                            "title": "Add stepped slices",
                            "repository_url": "https://github.com/abs-lang/abs",
                            "language": "go",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        trials_dir = raw_dir / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        for task_id, runs in [
            (
                "abs-module-cache-flags",
                [
                    {
                        "id": "run-mx-1",
                        "modelId": "opusfivefive",
                        "taskId": "abs-module-cache-flags",
                        "outcome": "passed",
                        "grade": {"errored": False, "exceptionType": None, "timeoutScoredAsFailure": False},
                        "cost": 1.25,
                        "outputTokens": 5400,
                    },
                    # Duplicate run-mx-1
                    {
                        "id": "run-mx-1",
                        "modelId": "opusfivefive",
                        "taskId": "abs-module-cache-flags",
                        "outcome": "passed",
                        "grade": {"errored": False, "exceptionType": None, "timeoutScoredAsFailure": False},
                        "cost": 1.25,
                        "outputTokens": 5400,
                    },
                ],
            ),
            (
                "abs-stepped-slices",
                [
                    {
                        "id": "run-mx-2",
                        "modelId": "deepseekfourone",
                        "taskId": "abs-stepped-slices",
                        "outcome": "failed",
                        "grade": {
                            "errored": True,
                            "exceptionType": "AgentTimeoutError",
                            "timeoutScoredAsFailure": True,
                        },
                        "cost": None,
                        "outputTokens": 3100,
                    }
                ],
            ),
        ]:
            tdir = raw_dir / "tasks" / task_id
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "instruction.md").write_text(f"Mutated instruction for {task_id}.", encoding="utf-8")
            (tdir / "task.toml").write_text(f'[task]\nname = "{task_id}"\n', encoding="utf-8")
            (trials_dir / f"{task_id}.json").write_text(
                json.dumps(
                    {
                        "task": {"id": task_id, "repository": "abs-lang/abs"},
                        "models": [
                            {"id": "opusfivefive", "name": "Claude Opus 5.5", "effort": "max"},
                            {"id": "deepseekfourone", "name": "DeepSeek V4.1 Flash", "effort": "max"},
                        ],
                        "runs": runs,
                    }
                ),
                encoding="utf-8",
            )
        return

    if source == "search-swe":
        for task_id, ds in [
            ("agentic-search", "BrowseComp-Plus"),
            ("agentic-search-vectorless", "BrowseComp-Plus"),
        ]:
            tdir = raw_dir / "tasks" / task_id
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "instruction.md").write_text(f"Optimize search for {task_id}.", encoding="utf-8")
            (tdir / "task.toml").write_text(
                f'[task]\nname = "search-swe/{task_id}"\n[metadata]\ndataset = "{ds}"\n',
                encoding="utf-8",
            )
        (raw_dir / "results.json").write_text(
            json.dumps(
                {
                    "tasks": [
                        {"name": "agentic-search", "title": "Agentic Search", "hardware": "cpu"},
                        {"name": "agentic-search-vectorless", "title": "Agentic Search Vectorless", "hardware": "cpu"},
                    ],
                    "entries": [],
                    "trials": [
                        {
                            "id": "ss-trial-1",
                            "task": "agentic-search",
                            "agent_seconds": 120.5,
                            "agent_status": "completed",
                            "configuration": {
                                "agent": "Claude Code",
                                "effort": "max",
                                "model": "anthropic/claude-opus-5.5",
                            },
                            "reward": {"gold_recall_at_5": 0.72, "reward": 0.72},
                            "score": 72.0,
                            "tokens": {"input_tokens": 10000, "cached_input_tokens": 7000, "output_tokens": 1800},
                            "cost_usd": 0.95,
                        },
                        # Duplicate trial for dedup check
                        {
                            "id": "ss-trial-1",
                            "task": "agentic-search",
                            "agent_seconds": 120.5,
                            "agent_status": "completed",
                            "configuration": {
                                "agent": "Claude Code",
                                "effort": "max",
                                "model": "anthropic/claude-opus-5.5",
                            },
                            "reward": {"gold_recall_at_5": 0.72, "reward": 0.72},
                            "score": 72.0,
                            "tokens": {"input_tokens": 10000, "cached_input_tokens": 7000, "output_tokens": 1800},
                            "cost_usd": 0.95,
                        },
                        {
                            "id": "ss-trial-2",
                            "task": "agentic-search-vectorless",
                            "agent_seconds": 7200.0,
                            "agent_status": "AgentTimeoutError",
                            "configuration": {
                                "agent": "Pi",
                                "effort": "max",
                                "model": "deepseek/deepseek-v4.1-flash-1017",
                            },
                            "reward": 0.0,
                            "score": 0.0,
                            "tokens": {"input_tokens": 9000, "cached_input_tokens": 1000, "output_tokens": 600},
                            "cost_usd": None,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        return

    if source == "terminal-tasks-open":
        (raw_dir / "registry.json").write_text(
            json.dumps(
                [
                    {
                        "name": "terminal-tasks-open",
                        "version": "1.0.0",
                        "tasks": [
                            {"name": "auction-crash-invoice-bounds", "path": "tasks/auction-crash-invoice-bounds"},
                            {"name": "antibody-n-glycan-ms-assignment", "path": "tasks/antibody-n-glycan-ms-assignment"},
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        for task_id, cat in [
            ("auction-crash-invoice-bounds", "Software"),
            ("antibody-n-glycan-ms-assignment", "Science"),
        ]:
            tdir = raw_dir / "tasks" / task_id
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "instruction.md").write_text(f"Complete {task_id}.", encoding="utf-8")
            (tdir / "task.toml").write_text(
                f'[task]\nname = "vettoai/{task_id}"\n[metadata]\ncategory = "{cat}"\n',
                encoding="utf-8",
            )
        rows = [
            {
                "configuration": "claude-opus-5.5-claude-code-xhigh",
                "model": "Claude Opus 5.5",
                "agent": "Claude Code",
                "reasoning": "xhigh",
                "task": "auction-crash-invoice-bounds",
                "trial": "auction-crash-invoice-bounds__1",
                "reward": "1",
                "path": "trials/claude-opus-5.5-claude-code-xhigh/auction-crash-invoice-bounds__1",
            },
            # Duplicate CSV row
            {
                "configuration": "claude-opus-5.5-claude-code-xhigh",
                "model": "Claude Opus 5.5",
                "agent": "Claude Code",
                "reasoning": "xhigh",
                "task": "auction-crash-invoice-bounds",
                "trial": "auction-crash-invoice-bounds__1",
                "reward": "1",
                "path": "trials/claude-opus-5.5-claude-code-xhigh/auction-crash-invoice-bounds__1",
            },
            {
                "configuration": "deepseek-v4.1-flash-terminus-2-xhigh",
                "model": "DeepSeek V4.1 Flash",
                "agent": "Terminus 2",
                "reasoning": "xhigh",
                "task": "antibody-n-glycan-ms-assignment",
                "trial": "antibody-n-glycan-ms-assignment__1",
                "reward": "0",
                "path": "trials/deepseek-v4.1-flash-terminus-2-xhigh/antibody-n-glycan-ms-assignment__1",
            },
        ]
        with (raw_dir / "trials.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        p1 = raw_dir / rows[0]["path"] / "result.json"
        p1.parent.mkdir(parents=True, exist_ok=True)
        p1.write_text(
            json.dumps(
                {
                    "task_name": "vettoai/auction-crash-invoice-bounds",
                    "trial_name": "auction-crash-invoice-bounds__1",
                    "agent_result": {
                        "n_input_tokens": 50000,
                        "n_cache_tokens": 30000,
                        "n_output_tokens": 4000,
                        "cost_usd": 1.15,
                    },
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "exception_info": None,
                    "agent_execution": {
                        "started_at": "2026-11-15T10:00:00Z",
                        "finished_at": "2026-11-15T10:02:30Z",
                    },
                }
            ),
            encoding="utf-8",
        )
        p2 = raw_dir / rows[2]["path"] / "result.json"
        p2.parent.mkdir(parents=True, exist_ok=True)
        p2.write_text(
            json.dumps(
                {
                    "task_name": "vettoai/antibody-n-glycan-ms-assignment",
                    "trial_name": "antibody-n-glycan-ms-assignment__1",
                    "agent_result": {
                        "n_input_tokens": 22000,
                        "n_cache_tokens": 0,
                        "n_output_tokens": 1200,
                        "cost_usd": None,
                    },
                    "verifier_result": {"rewards": {"reward": 0.0}},
                    "exception_info": {"exception_type": "AgentTimeoutError"},
                    "agent_execution": {
                        "started_at": "2026-11-15T11:00:00Z",
                        "finished_at": "2026-11-15T12:00:00Z",
                    },
                }
            ),
            encoding="utf-8",
        )
        return

    raise ValueError(f"Unknown source: {source}")


@pytest.mark.parametrize("source", SOURCES)
def test_each_benchmark_source_has_isolated_download_and_convert_scripts(source: str, tmp_path: Path):
    source_dir = Path("benchmark-data") / source
    assert (source_dir / "download.py").exists()
    assert (source_dir / "convert.py").exists()
    raw_dir = tmp_path / "raw" / source
    _write_source_specific_fixture(source, raw_dir)
    out_jsonl = tmp_path / "normalized" / f"{source}.jsonl"
    res = subprocess.run(
        [sys.executable, str(source_dir / "convert.py"), "--raw-dir", str(raw_dir), "--out-jsonl", str(out_jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    rows = [
        NormalizedBenchmarkRecord.model_validate_json(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2  # 3 raw trials with 1 duplicate -> deduplicated to 2
    assert all(r.source_benchmark == source and r.task_text.strip() for r in rows)
    assert all(r.group_key.startswith(f"{source}:") for r in rows)
    timeout_rows = [r for r in rows if r.failure_type == "timeout"]
    assert len(timeout_rows) == 1
    assert timeout_rows[0].cost_usd is None  # missing cost must not become 0.0
    passed_rows = [r for r in rows if r.passed]
    assert len(passed_rows) == 1
    assert passed_rows[0].failure_type == "value_correct"


@pytest.mark.parametrize(
    "bad_target",
    [
        "https://example.com/archive.tar.gz",
        "https://example.com/image.tar",
        "https://example.com/corpus.zip",
        "https://example.com/model.bin",
        "https://example.com/disk.iso",
        "https://example.com/rootfs.img",
        "https://example.com/tasks/t1/environment/Dockerfile",
        "https://huggingface.co/datasets/search-swe/Search-SWE/resolve/main/tasks/t1/corpus.jsonl",
        "https://example.com/trials/123/trajectory.json.gz",
    ],
)
def test_download_guard_rejects_disallowed_extensions_and_assets(bad_target: str, tmp_path: Path):
    guard = DownloadGuard(out_dir=tmp_path, max_bytes=1024 * 1024)
    with pytest.raises(DownloadGuardError):
        guard.validate_target(bad_target, dest_relpath=Path("bad_file.json"))


def test_download_guard_rejects_oversized_content_length_and_stream(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/big-header.json":
            return httpx.Response(200, content=b"{}", headers={"Content-Length": "500"})
        if request.url.path == "/big-stream.json":
            return httpx.Response(200, content=b'{"x":"' + b"a" * 300 + b'"}')
        return httpx.Response(200, content=b'{"ok":true}')

    client = httpx.Client(transport=httpx.MockTransport(handler))
    guard = DownloadGuard(out_dir=tmp_path, max_bytes=200, client=client)

    # Small valid request succeeds
    ok_path = guard.download_file("https://example.com/small.json", Path("small.json"))
    assert ok_path.exists()

    # Content-Length exceeding remaining budget fails BEFORE writing
    with pytest.raises(DownloadGuardError, match="max-bytes|budget|limit"):
        guard.download_file("https://example.com/big-header.json", Path("big-header.json"))
    assert not (tmp_path / "big-header.json").exists()

    # Streamed payload exceeding remaining budget fails mid-stream WITHOUT writing
    with pytest.raises(DownloadGuardError, match="max-bytes|budget|limit"):
        guard.download_file("https://example.com/big-stream.json", Path("big-stream.json"))
    assert not (tmp_path / "big-stream.json").exists()


def _mock_transport_for_source(source: str) -> httpx.MockTransport:
    if source == "terminal-bench-4.1":
        def tb_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/registry.json"):
                return httpx.Response(200, json=[{"tasks": [{"name": "shadow-relay", "path": "tasks/shadow-relay"}]}])
            if url.endswith("/instruction.md"):
                return httpx.Response(200, text="Solve shadow-relay.")
            if url.endswith("/task.toml"):
                return httpx.Response(200, text='[metadata]\ncategory = "Security"\n')
            if "api/waffle" in url:
                return httpx.Response(
                    200,
                    json={
                        "jobs": ["job-1"],
                        "doms": [
                            {
                                "name": "Security",
                                "tasks": [
                                    {
                                        "task": "shadow-relay",
                                        "ts": [
                                            {"o": "p", "m": "Claude Opus 5.5 / Claude Code", "r": "9ab09ca7", "id": "t1", "j": "job-1", "e": None}
                                        ],
                                    }
                                ],
                            }
                        ],
                    },
                )
            if "leaderboard-read" in url:
                return httpx.Response(
                    200,
                    json={
                        "rows": [
                            {
                                "id": "9ab09ca7-0000-0000-0000-000000000000",
                                "metadata": {
                                    "agent_display": {"label": "Claude Code"},
                                    "model_display": {"label": "Claude Opus 5.5"},
                                    "reasoning_effort": "max",
                                },
                            }
                        ]
                    },
                )
            if "/rest/v1/trial" in url:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": "t1",
                            "job_id": "job-1",
                            "task_name": "terminal-bench/shadow-relay",
                            "trial_name": "shadow-relay__1",
                            "rewards": {"reward": 1.0},
                            "exception_type": None,
                            "status": "completed",
                            "started_at": "2026-11-13T00:00:00Z",
                            "finished_at": "2026-11-13T00:01:00Z",
                            "agent_execution_started_at": "2026-11-13T00:00:05Z",
                            "agent_execution_finished_at": "2026-11-13T00:00:55Z",
                            "agent_name": "claude-code",
                            "agent_model": "anthropic/claude-opus-5-5",
                            "agent_kwargs": {"reasoning_effort": "max"},
                            "trial_model": [{"n_input_tokens": 500, "n_output_tokens": 100, "n_cache_tokens": 300, "cost_usd": 0.05}],
                        }
                    ],
                )
            return httpx.Response(404)

        return httpx.MockTransport(tb_handler)

    if source == "maxxbench":
        import html as _html

        props = _html.escape(
            json.dumps(
                {
                    "task": [0, {"id": [0, "abs-flags"], "repository": [0, "abs-lang/abs"]}],
                    "models": [1, [[0, {"id": [0, "opusfivefive"], "name": [0, "Claude Opus 5.5"], "effort": [0, "max"]}]]],
                    "runs": [
                        1,
                        [
                            [
                                0,
                                {
                                    "id": [0, "run-1"],
                                    "modelId": [0, "opusfivefive"],
                                    "taskId": [0, "abs-flags"],
                                    "outcome": [0, "passed"],
                                    "grade": [0, {"exceptionType": [0, None], "timeoutScoredAsFailure": [0, False]}],
                                    "cost": [0, 0.8],
                                    "outputTokens": [0, 1200],
                                },
                            ]
                        ],
                    ],
                }
            ),
            quote=True,
        )

        def mx_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/manifest.json"):
                return httpx.Response(200, json={"tasks": [{"task_id": "abs-flags", "repository_url": "https://github.com/abs-lang/abs"}]})
            if url.endswith("/instruction.md"):
                return httpx.Response(200, text="Adapt flags.")
            if url.endswith("/task.toml"):
                return httpx.Response(200, text='[task]\nname = "abs-flags"\n')
            if url.endswith("/data/tasks/abs-flags/"):
                return httpx.Response(
                    200,
                    text=f'<html><astro-island component-url="/_astro/TaskEvidence.js" props="{props}"></astro-island></html>',
                )
            return httpx.Response(404)

        return httpx.MockTransport(mx_handler)

    if source == "search-swe":
        def ss_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/results.json"):
                return httpx.Response(
                    200,
                    json={
                        "tasks": [{"name": "agentic-search", "title": "Agentic Search"}],
                        "entries": [],
                        "trials": [
                            {
                                "id": "ss-1",
                                "task": "agentic-search",
                                "agent_seconds": 60.0,
                                "agent_status": "completed",
                                "configuration": {"agent": "Claude Code", "effort": "max", "model": "anthropic/claude-opus-5.5"},
                                "reward": {"gold_recall_at_5": 0.65, "reward": 0.65},
                                "score": 65.0,
                                "tokens": {"input_tokens": 1000, "cached_input_tokens": 500, "output_tokens": 200},
                                "cost_usd": 0.12,
                            }
                        ],
                    },
                )
            if url.endswith("/instruction.md"):
                return httpx.Response(200, text="Optimize retrieval over docs.")
            if url.endswith("/task.toml"):
                return httpx.Response(200, text='[metadata]\ndataset = "BrowseComp-Plus"\n')
            return httpx.Response(404)

        return httpx.MockTransport(ss_handler)

    if source == "terminal-tasks-open":
        def vt_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/registry.json"):
                return httpx.Response(200, json=[{"tasks": [{"name": "t1", "path": "tasks/t1"}]}])
            if url.endswith("/instruction.md"):
                return httpx.Response(200, text="Complete t1.")
            if url.endswith("/task.toml"):
                return httpx.Response(200, text='[metadata]\ncategory = "Software"\n')
            if url.endswith("/trials.csv"):
                return httpx.Response(
                    200,
                    text=(
                        "configuration,model,agent,reasoning,task,trial,reward,path\n"
                        "cfg1,Claude Opus 5.5,Claude Code,xhigh,t1,t1__1,1,trials/cfg1/t1__1\n"
                    ),
                )
            if url.endswith("/result.json"):
                return httpx.Response(
                    200,
                    json={
                        "agent_result": {"n_input_tokens": 900, "n_cache_tokens": 400, "n_output_tokens": 100, "cost_usd": 0.09},
                        "verifier_result": {"rewards": {"reward": 1.0}},
                        "exception_info": None,
                        "agent_execution": {"started_at": "2026-11-15T00:00:00Z", "finished_at": "2026-11-15T00:00:30Z"},
                    },
                )
            return httpx.Response(404)

        return httpx.MockTransport(vt_handler)

    raise ValueError(source)


@pytest.mark.parametrize("source", SOURCES)
def test_download_scripts_enforce_max_bytes_and_work_offline_with_mock_transport(
    source: str, tmp_path: Path
):
    dl_mod = _load_script_module(Path("benchmark-data") / source / "download.py", f"{source}_dl")
    cv_mod = _load_script_module(Path("benchmark-data") / source / "convert.py", f"{source}_cv")

    raw_ok = tmp_path / source / "ok"
    client_ok = httpx.Client(transport=_mock_transport_for_source(source))
    dl_mod.download(out_dir=raw_ok, max_bytes=1024 * 1024, client=client_ok)

    out_jsonl = tmp_path / source / "out.jsonl"
    count = cv_mod.convert(raw_dir=raw_ok, out_jsonl=out_jsonl)
    assert count == 1
    rec = NormalizedBenchmarkRecord.model_validate_json(out_jsonl.read_text(encoding="utf-8").strip())
    assert rec.source_benchmark == source
    assert rec.passed is True

    client_tiny = httpx.Client(transport=_mock_transport_for_source(source))
    with pytest.raises(DownloadGuardError):
        dl_mod.download(out_dir=tmp_path / source / "tiny", max_bytes=20, client=client_tiny)


def test_download_guard_rejects_traversal_and_binary_content_type(tmp_path: Path):
    guard = DownloadGuard(out_dir=tmp_path, max_bytes=10000)
    with pytest.raises(DownloadGuardError, match="traversal"):
        guard.validate_target("https://example.com/a.json", Path("../escape.json"))
    with pytest.raises(DownloadGuardError, match="extension"):
        guard.validate_target("https://example.com/a.json", Path("a.tar.gz"))

    def binary_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"binary", headers={"Content-Type": "application/octet-stream"})

    guard_bin = DownloadGuard(
        out_dir=tmp_path,
        max_bytes=10000,
        client=httpx.Client(transport=httpx.MockTransport(binary_handler)),
    )
    with pytest.raises(DownloadGuardError, match="Content-Type"):
        guard_bin.download_file("https://example.com/pretend.json", Path("pretend.json"))

    # skip_existing still enforces max_bytes against cached file sizes
    cached_rel = Path("cached.json")
    (tmp_path / cached_rel).write_bytes(b"0" * 150)
    guard_cached = DownloadGuard(
        out_dir=tmp_path,
        max_bytes=100,
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"{}"))),
    )
    with pytest.raises(DownloadGuardError, match="max-bytes"):
        guard_cached.download_file("https://example.com/cached.json", cached_rel, skip_existing=True)


def test_terminal_bench_converter_falls_back_to_detail_agent_fields(tmp_path: Path):
    raw_dir = tmp_path / "raw_tb_fallback"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "registry.json").write_text(
        json.dumps([{"tasks": [{"name": "shadow-relay", "path": "tasks/shadow-relay"}]}]),
        encoding="utf-8",
    )
    tdir = raw_dir / "tasks" / "shadow-relay"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "instruction.md").write_text("Solve shadow-relay.", encoding="utf-8")
    (tdir / "task.toml").write_text('[metadata]\ncategory = "Security"\n', encoding="utf-8")
    # Omit leaderboard.json and leave waffle m="" so convert.py exercises detail.agent_* fallback
    (raw_dir / "waffle.json").write_text(
        json.dumps(
            {
                "jobs": ["job-1"],
                "doms": [
                    {
                        "name": "Security",
                        "tasks": [
                            {
                                "task": "shadow-relay",
                                "ts": [
                                    {"o": "p", "m": "", "r": "missing-row", "id": "trial-1", "j": "job-1", "e": None},
                                    {"o": "f", "m": "", "r": "missing-row-2", "id": "trial-2", "j": "job-1", "e": "RuntimeError"},
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    jobs_dir = raw_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-1.json").write_text(
        json.dumps(
            [
                {
                    "id": "trial-1",
                    "job_id": "job-1",
                    "task_name": "terminal-bench/shadow-relay",
                    "rewards": {"reward": 1.0},
                    "agent_name": "copilot-cli",
                    "agent_model": "fusion",
                    "agent_kwargs": {"fusion_tier": "max"},
                    "trial_model": [],
                },
                {
                    "id": "trial-2",
                    "job_id": "job-1",
                    "task_name": "terminal-bench/shadow-relay",
                    "rewards": {"reward": 0.0},
                    "agent_name": "claude-code",
                    "agent_model": "anthropic/claude-opus-5-5",
                    "agent_kwargs": {"reasoning_effort": "none"},
                    "trial_model": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    cv_mod = _load_script_module(Path("benchmark-data/terminal-bench-4.1/convert.py"), "tb_cv_fallback")
    out_jsonl = tmp_path / "tb_fallback.jsonl"
    assert cv_mod.convert(raw_dir=raw_dir, out_jsonl=out_jsonl) == 2
    rows = [
        NormalizedBenchmarkRecord.model_validate_json(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_tid = {r.trial_id: r for r in rows}
    assert by_tid["trial-1"].raw_model_id == "fusion"
    assert by_tid["trial-1"].harness == "copilot-cli"
    assert by_tid["trial-1"].thinking == "max"
    assert by_tid["trial-2"].raw_model_id == "anthropic/claude-opus-5-5"
    assert by_tid["trial-2"].harness == "claude-code"
    assert by_tid["trial-2"].thinking == "none"


@pytest.mark.parametrize(
    "redirect_target",
    [
        "https://cdn.example.com/tasks/t1/environment/Dockerfile",
        "https://cdn.example.com/tasks/t1/tests/test.sh",
        "https://cdn.example.com/blobs/archive.tar.gz",
        "https://cdn.example.com/data/corpus.jsonl",
    ],
)
def test_download_guard_blocks_unsafe_redirect_targets(redirect_target: str, tmp_path: Path):
    def redirect_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.com/safe.json":
            return httpx.Response(302, headers={"Location": redirect_target})
        return httpx.Response(200, content=b"{}", headers={"Content-Type": "application/json"})

    guard = DownloadGuard(
        out_dir=tmp_path,
        max_bytes=10000,
        client=httpx.Client(follow_redirects=True, transport=httpx.MockTransport(redirect_handler)),
    )
    with pytest.raises(DownloadGuardError):
        guard.download_file("https://example.com/safe.json", Path("safe.json"))
    assert not (tmp_path / "safe.json").exists()


def test_download_guard_allows_extensionless_lfs_redirect_and_blocks_html_or_media(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://huggingface.co/datasets/org/repo/resolve/main/data.json":
            return httpx.Response(
                302,
                headers={"Location": "https://huggingface.co/api/resolve-cache/datasets/org/repo/abc123def"},
            )
        if url.endswith("/abc123def"):
            return httpx.Response(200, text='{"ok": true}', headers={"Content-Type": "text/plain; charset=utf-8"})
        if url.endswith("/err.json"):
            return httpx.Response(200, text="<html>Error page</html>", headers={"Content-Type": "text/html; charset=utf-8"})
        if url.endswith("/meta/"):
            return httpx.Response(200, text="<html><body>ok</body></html>", headers={"Content-Type": "text/html; charset=utf-8"})
        if url.endswith("/pic.json"):
            return httpx.Response(200, content=b"PNG", headers={"Content-Type": "image/png"})
        if url.endswith("/vid.json"):
            return httpx.Response(200, content=b"MP4", headers={"Content-Type": "video/mp4"})
        if url.endswith("/aud.json"):
            return httpx.Response(200, content=b"MP3", headers={"Content-Type": "audio/mpeg"})
        if url.endswith("/doc.json"):
            return httpx.Response(200, content=b"%PDF", headers={"Content-Type": "application/pdf"})
        return httpx.Response(404)

    guard = DownloadGuard(
        out_dir=tmp_path,
        max_bytes=10000,
        client=httpx.Client(follow_redirects=True, transport=httpx.MockTransport(handler)),
    )
    # Extensionless HF resolve-cache redirect succeeds cleanly
    saved = guard.download_file(
        "https://huggingface.co/datasets/org/repo/resolve/main/data.json",
        Path("data.json"),
    )
    assert json.loads(saved.read_text(encoding="utf-8")) == {"ok": True}

    # Unexpected 200 text/html is rejected unless allow_html_metadata=True
    with pytest.raises(DownloadGuardError, match="HTML Content-Type"):
        guard.download_file("https://example.com/err.json", Path("err.json"))
    html_bytes = guard.fetch_bytes(
        "https://example.com/meta/",
        dest_relpath=Path("meta.json"),
        allow_html_metadata=True,
    )
    assert b"<html>" in html_bytes

    for bad_path in ("pic.json", "vid.json", "aud.json", "doc.json"):
        with pytest.raises(DownloadGuardError, match="Content-Type"):
            guard.download_file(f"https://example.com/{bad_path}", Path(bad_path))


def test_deduplicate_records_merges_missing_telemetry_and_rejects_verdict_conflict(caplog):
    base = NormalizedBenchmarkRecord(
        task_id="t1",
        source_benchmark="terminal-bench-4.1",
        group_key="terminal-bench-4.1:security",
        task_text="Solve t1.",
        raw_model_id="Claude Opus 5.5",
        harness="Claude Code",
        thinking="max",
        trial_id="trial-1",
        passed=True,
        failure_type="value_correct",
        input_tokens=None,
        output_tokens=None,
        cached_tokens=None,
        cost_usd=None,
        latency_sec=None,
    )
    richer = base.model_copy(
        update={
            "input_tokens": 1200,
            "output_tokens": 300,
            "cached_tokens": 800,
            "cost_usd": 0.42,
            "latency_sec": 12.5,
        }
    )
    with caplog.at_level("WARNING", logger="offline.ingest.schema"):
        merged = deduplicate_records([base, richer])
    assert len(merged) == 1
    assert merged[0].cost_usd == 0.42
    assert merged[0].input_tokens == 1200
    assert merged[0].latency_sec == 12.5
    assert "Enriched duplicate trial" in caplog.text

    conflicting = base.model_copy(update={"passed": False, "failure_type": "other"})
    with pytest.raises(ValueError, match="Conflicting 'passed' verdict"):
        deduplicate_records([base, conflicting])


def test_failure_type_normalization_taxonomy():
    assert normalize_failure_type(True, None) == "value_correct"
    assert normalize_failure_type(False, "JsonDecodeError: bad json") == "format_error"
    assert normalize_failure_type(True, "AgentTimeoutError", is_timeout=True) == "timeout"
    assert normalize_failure_type(False, "NonZeroAgentExitCodeError") == "other"


def test_benchmark_row_schema_validation():
    row = BenchmarkRow(
        task_id="shadow-relay",
        source_benchmark="terminal-bench-4.1",
        group_key="terminal-bench-4.1:security",
        task_text="Solve shadow relay.",
        raw_model_id="anthropic/claude-opus-5-5",
        canonical_model_id="claude-opus-5-5",
        harness="claude-code",
        thinking="max",
        n_trials=5,
        pass_rate=0.8,
        failure_type="value_correct",
        input_tokens=10000.0,
        output_tokens=2000.0,
        cached_tokens=7000.0,
        cost_usd=0.55,
        cost_source="reported",
        cost_is_lower_bound=False,
        latency_sec=45.0,
        is_proxy_mapping=False,
        proxy_penalty_usd=0.0,
        split="discovery",
    )
    assert row.pass_rate == 0.8
    with pytest.raises(Exception):
        BenchmarkRow(**{**row.model_dump(), "split": "invalid_split"})
