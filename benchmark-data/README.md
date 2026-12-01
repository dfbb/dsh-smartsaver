# Benchmark Data Ingestion Adapters (`benchmark-data/`)

Each subdirectory under `benchmark-data/<source>/` is an isolated, plug-and-play CLI adapter that fetches lightweight task descriptions and per-trial evaluation records from one upstream benchmark and converts them into the canonical `NormalizedBenchmarkRecord` JSONL contract defined in [offline/ingest/schema.py](../offline/ingest/schema.py).

## P0 Sources

| Source | Target Tasks | Upstream Metadata & Score Endpoints | Group Key Basis |
| :--- | :---: | :--- | :--- |
| `terminal-bench-4.1` | 66 | HuggingFace `harborframework/terminal-bench@v4.1.0` (`registry.json`, `instruction.md`, `task.toml`) + `tbench.ai/api/waffle?version=4.1` + Harbor Hub Supabase `leaderboard-read` & `trial`/`trial_model` | `(source_benchmark, domain)` |
| `maxxbench` | 89 | GitHub `unlap-labs/maxxbench` (`tasks/manifest.json`, `instruction.md`, `task.toml`) + `maxxbench.unlap.ai/data/tasks/<task_id>/` (`TaskEvidence`) | `(source_benchmark, repository)` |
| `search-swe` | 47 | GitHub `VectorSpaceLab/Search-SWE` (`instruction.md`, `task.toml`) + `search-swe.github.io/leaderboard/results.json` | `(source_benchmark, dataset_or_family)` |
| `terminal-tasks-open` | 30 | HuggingFace `VettoAI/terminal-tasks-open` (`registry.json`, `instruction.md`, `task.toml`) + `VettoAI/terminal-tasks-open-trials` (`trials.csv`, `result.json`) | `(source_benchmark, category)` |

## Hard Download Boundary

Every `download.py` uses `offline.ingest.guards.DownloadGuard` to enforce:

1. **Extension & asset exclusion:** Only lightweight text/table metadata (`.json`, `.jsonl`, `.yaml`, `.yml`, `.toml`, `.md`, `.txt`, `.csv`, `.tsv`, `.parquet`) may be written. Archives, images, container definitions (`Dockerfile`, `docker-compose`), sandbox `/environment/` / `/tests/` / `/solution/` files, trajectory dumps, and retrieval corpora (`corpus.*`) are rejected before download.
2. **Strict `--max-bytes` cap:** Default `50 MiB` (`52,428,800` bytes) per source, checked on both `Content-Length` headers and streamed chunk counts.

## Unified CLI Contract

```bash
# 1. Fetch lightweight raw metadata & per-trial score files (gitignored under data/raw/)
.venv/bin/python benchmark-data/<source>/download.py --out-dir data/raw/<source> [--max-bytes 52428800]

# 2. Convert raw source artifacts into deduplicated NormalizedBenchmarkRecord JSONL
.venv/bin/python benchmark-data/<source>/convert.py --raw-dir data/raw/<source> --out-jsonl data/raw/normalized/<source>.jsonl
```

### `NormalizedBenchmarkRecord` Fields

- `task_id` (`str`), `source_benchmark` (`str`), `group_key` (`str`), `task_text` (`str`)
- `raw_model_id` (`str`), `harness` (`str`), `thinking` (`str | None`), `trial_id` (`str`)
- `passed` (`bool`), `failure_type` (`"value_correct" | "format_error" | "timeout" | "other" | None`)
- `input_tokens` (`int | None`), `output_tokens` (`int | None`), `cached_tokens` (`int | None`)
- `cost_usd` (`float | None`, preserved as `None` when missing—never fabricated as `0.0`), `latency_sec` (`float | None`)
- Exact duplicates on `(task_id, raw_model_id, harness, thinking, trial_id)` are deduplicated in `convert.py`.

## Adding a New Benchmark Source

1. Create `benchmark-data/<new-source>/download.py` and `convert.py` accepting `--out-dir` / `--max-bytes` and `--raw-dir` / `--out-jsonl`.
2. Reuse `DownloadGuard` for all network requests and `NormalizedBenchmarkRecord` + `write_normalized_jsonl` for output validation and deduplication.
3. Add a source fixture case to `tests/offline/test_benchmark_data_converters.py`.
