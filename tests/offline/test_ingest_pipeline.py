from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from offline.ingest.pipeline import (
    assert_no_split_leakage,
    build_unified_dataset,
    main as pipeline_main,
    run_all_benchmark_adapters,
)
from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl


def _write_synthetic_normalized_jsonls(norm_dir: Path) -> None:
    """Create 4 synthetic normalized JSONLs covering families, duplicates, timeouts, and NaN cells."""
    norm_dir.mkdir(parents=True, exist_ok=True)

    tb_records = [
        # Group 1 (2 tasks): duplicate trial_id should deduplicate cleanly; multi-trial pass_rate=0.5
        NormalizedBenchmarkRecord(
            task_id="tb-task-1",
            source_benchmark="terminal-bench-4.1",
            group_key="terminal-bench-4.1:security",
            task_text="Inspect security relay config.",
            raw_model_id="raw_ds",
            harness="claude-code",
            thinking=None,
            trial_id="t1",
            passed=True,
            failure_type="value_correct",
            input_tokens=1000,
            output_tokens=200,
            cached_tokens=500,
            cost_usd=0.05,
            latency_sec=12.0,
        ),
        NormalizedBenchmarkRecord(
            task_id="tb-task-1",
            source_benchmark="terminal-bench-4.1",
            group_key="terminal-bench-4.1:security",
            task_text="Inspect security relay config.",
            raw_model_id="raw_ds",
            harness="claude-code",
            thinking=None,
            trial_id="t1",
            passed=True,
            failure_type="value_correct",
            input_tokens=1000,
            output_tokens=200,
            cached_tokens=500,
            cost_usd=0.05,
            latency_sec=12.0,
        ),
        NormalizedBenchmarkRecord(
            task_id="tb-task-1",
            source_benchmark="terminal-bench-4.1",
            group_key="terminal-bench-4.1:security",
            task_text="Inspect security relay config.",
            raw_model_id="raw_ds",
            harness="claude-code",
            thinking=None,
            trial_id="t2",
            passed=False,
            failure_type="other",
            input_tokens=1200,
            output_tokens=300,
            cached_tokens=400,
            cost_usd=0.06,
            latency_sec=14.0,
        ),
        NormalizedBenchmarkRecord(
            task_id="tb-task-1",
            source_benchmark="terminal-bench-4.1",
            group_key="terminal-bench-4.1:security",
            task_text="Inspect security relay config.",
            raw_model_id="raw_opus",
            harness="claude-code",
            thinking="max",
            trial_id="t1",
            passed=True,
            failure_type="value_correct",
            input_tokens=2000,
            output_tokens=400,
            cached_tokens=1000,
            cost_usd=0.20,
            latency_sec=20.0,
        ),
        NormalizedBenchmarkRecord(
            task_id="tb-task-2",
            source_benchmark="terminal-bench-4.1",
            group_key="terminal-bench-4.1:security",
            task_text="Patch kernel live state.",
            raw_model_id="raw_ds",
            harness="claude-code",
            thinking=None,
            trial_id="t1",
            passed=False,
            failure_type="timeout",
            input_tokens=5000,
            output_tokens=1000,
            cached_tokens=1000,
            cost_usd=0.0,  # Timeout zero-cost with tokens -> derive from pricing + lower bound
            latency_sec=600.0,
        ),
        # Group 2: timeout with missing tokens and cost=0 -> cost_usd=None, cost_source="missing"
        NormalizedBenchmarkRecord(
            task_id="tb-task-3",
            source_benchmark="terminal-bench-4.1",
            group_key="terminal-bench-4.1:systems",
            task_text="Debug systemd unit ordering.",
            raw_model_id="raw_ds",
            harness="claude-code",
            thinking=None,
            trial_id="t1",
            passed=False,
            failure_type="timeout",
            input_tokens=None,
            output_tokens=None,
            cached_tokens=None,
            cost_usd=0.0,
            latency_sec=600.0,
        ),
        # Unmapped raw model should stay canonical_model_id=None and not pollute canonical matrix
        NormalizedBenchmarkRecord(
            task_id="tb-task-3",
            source_benchmark="terminal-bench-4.1",
            group_key="terminal-bench-4.1:systems",
            task_text="Debug systemd unit ordering.",
            raw_model_id="raw_unmapped_model",
            harness="claude-code",
            thinking=None,
            trial_id="t1",
            passed=True,
            failure_type="value_correct",
            input_tokens=500,
            output_tokens=100,
            cached_tokens=0,
            cost_usd=0.01,
            latency_sec=5.0,
        ),
    ]
    write_normalized_jsonl(tb_records, norm_dir / "terminal-bench-4.1.jsonl")

    maxx_records = [
        NormalizedBenchmarkRecord(
            task_id="mx-task-1",
            source_benchmark="maxxbench",
            group_key="maxxbench:org/repo-a",
            task_text="Fix migration bug in repo-a.",
            raw_model_id="raw_ds",
            harness="mini-swe-agent",
            thinking=None,
            trial_id="r1",
            passed=False,
            failure_type="other",
            input_tokens=4000,
            output_tokens=500,
            cached_tokens=0,
            cost_usd=None,  # Missing cost with tokens -> derived_from_tokens, lower_bound=False
            latency_sec=None,
        ),
        NormalizedBenchmarkRecord(
            task_id="mx-task-1",
            source_benchmark="maxxbench",
            group_key="maxxbench:org/repo-a",
            task_text="Fix migration bug in repo-a.",
            raw_model_id="raw_opus",
            harness="mini-swe-agent",
            thinking="max",
            trial_id="r2",
            passed=True,
            failure_type="value_correct",
            input_tokens=None,
            output_tokens=450,
            cached_tokens=None,
            cost_usd=0.35,
            latency_sec=None,
        ),
        NormalizedBenchmarkRecord(
            task_id="mx-task-2",
            source_benchmark="maxxbench",
            group_key="maxxbench:org/repo-b",
            task_text="Refactor parser in repo-b.",
            raw_model_id="raw_opus",
            harness="mini-swe-agent",
            thinking="max",
            trial_id="r3",
            passed=True,
            failure_type="value_correct",
            input_tokens=None,
            output_tokens=300,
            cached_tokens=None,
            cost_usd=0.25,
            latency_sec=None,
        ),
    ]
    write_normalized_jsonl(maxx_records, norm_dir / "maxxbench.jsonl")

    swe_records = [
        NormalizedBenchmarkRecord(
            task_id="swe-task-1",
            source_benchmark="search-swe",
            group_key="search-swe:django",
            task_text="Locate queryset regression in django.",
            raw_model_id="raw_ds",
            harness="codex",
            thinking=None,
            trial_id="s1",
            passed=True,
            failure_type="value_correct",
            input_tokens=3000,
            output_tokens=300,
            cached_tokens=1000,
            cost_usd=0.0,  # Reported zero on non-timeout should stay reported
            latency_sec=9.0,
        ),
        NormalizedBenchmarkRecord(
            task_id="swe-task-2",
            source_benchmark="search-swe",
            group_key="search-swe:sympy",
            task_text="Locate symbolic simplify bug.",
            raw_model_id="raw_opus",
            harness="claude-code",
            thinking="none",
            trial_id="s2",
            passed=False,
            failure_type="format_error",
            input_tokens=None,
            output_tokens=None,
            cached_tokens=None,
            cost_usd=None,
            latency_sec=11.0,
        ),
    ]
    write_normalized_jsonl(swe_records, norm_dir / "search-swe.jsonl")

    tto_records = [
        NormalizedBenchmarkRecord(
            task_id="tto-task-1",
            source_benchmark="terminal-tasks-open",
            group_key="terminal-tasks-open:devops",
            task_text="Configure nginx upstream healthcheck.",
            raw_model_id="raw_ds",
            harness="terminus",
            thinking="xhigh",
            trial_id="o1",
            passed=True,
            failure_type="value_correct",
            input_tokens=1500,
            output_tokens=250,
            cached_tokens=0,
            cost_usd=0.02,
            latency_sec=8.0,
        ),
        NormalizedBenchmarkRecord(
            task_id="tto-task-2",
            source_benchmark="terminal-tasks-open",
            group_key="terminal-tasks-open:data",
            task_text="Clean corrupted parquet index.",
            raw_model_id="raw_opus",
            harness="claude-code",
            thinking="max",
            trial_id="o2",
            passed=True,
            failure_type="value_correct",
            input_tokens=2500,
            output_tokens=500,
            cached_tokens=500,
            cost_usd=0.18,
            latency_sec=15.0,
        ),
    ]
    write_normalized_jsonl(tto_records, norm_dir / "terminal-tasks-open.jsonl")


def test_grouped_four_way_split_preserves_family_and_nan_mask(tmp_path: Path):
    norm_dir = tmp_path / "normalized"
    _write_synthetic_normalized_jsonls(norm_dir)

    pricing = tmp_path / "pricing.json"
    pricing.write_text(
        json.dumps(
            {
                "deepseek-flash": {"in": 0.1, "cached_in": 0.02, "out": 0.3, "cache_write": 0.1},
                "claude-opus-5-5": {"in": 15.0, "cached_in": 1.5, "out": 75.0, "cache_write": 18.75},
            }
        ),
        encoding="utf-8",
    )
    mapping = tmp_path / "model_mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "raw_ds": {
                    "canonical_model_id": "deepseek-flash",
                    "thinking": None,
                    "is_proxy": False,
                    "proxy_penalty_usd": 0.0,
                },
                "raw_opus": {
                    "canonical_model_id": "claude-opus-5-5",
                    "thinking": "max",
                    "is_proxy": True,
                    "proxy_penalty_usd": 0.005,
                },
            }
        ),
        encoding="utf-8",
    )
    out_pq = tmp_path / "benchmark_results.parquet"
    out_mf = tmp_path / "dataset_split_manifest.json"

    summary = build_unified_dataset(norm_dir, pricing, mapping, out_pq, out_mf, seed=42)
    df = pd.read_parquet(out_pq)

    assert summary.total_tasks == 9
    assert summary.non_empty_task_text_rate == pytest.approx(1.0)
    assert summary.per_source_task_counts == {
        "maxxbench": 2,
        "search-swe": 2,
        "terminal-bench-4.1": 3,
        "terminal-tasks-open": 2,
    }
    assert len(summary.manifest_sha256) == 64

    # Same group_key must never span multiple splits, and all 4 splits must be present
    assert df.groupby("group_key")["split"].nunique().max() == 1
    assert set(df["split"].unique()) == {
        "discovery",
        "cv_train",
        "auto_gate_val",
        "frozen_milestone_holdout",
    }

    # Deduplication & multi-trial pass_rate check
    tb1_ds = df[(df["task_id"] == "tb-task-1") & (df["canonical_model_id"] == "deepseek-flash")]
    assert len(tb1_ds) == 1
    assert int(tb1_ds.iloc[0]["n_trials"]) == 2
    assert tb1_ds.iloc[0]["pass_rate"] == pytest.approx(0.5)

    # Timeout rules: cost=0 with tokens -> derived_from_tokens + lower bound; without tokens -> missing + lower bound
    timeout_rows = df[df["failure_type"] == "timeout"]
    assert len(timeout_rows) == 2
    assert timeout_rows["cost_is_lower_bound"].all()

    tb2_row = timeout_rows[timeout_rows["task_id"] == "tb-task-2"].iloc[0]
    assert tb2_row["cost_source"] == "derived_from_tokens"
    # (4000 * 0.1 + 1000 * 0.02 + 1000 * 0.3) / 1e6 = (400 + 20 + 300) / 1e6 = 0.00072
    assert tb2_row["cost_usd"] == pytest.approx(0.00072)

    tb3_ds = timeout_rows[(timeout_rows["task_id"] == "tb-task-3") & (timeout_rows["canonical_model_id"] == "deepseek-flash")].iloc[0]
    assert tb3_ds["cost_source"] == "missing"
    assert pd.isna(tb3_ds["cost_usd"])

    # Non-timeout missing cost with tokens -> derived_from_tokens, lower_bound=False
    mx1_ds = df[(df["task_id"] == "mx-task-1") & (df["canonical_model_id"] == "deepseek-flash")].iloc[0]
    assert mx1_ds["cost_source"] == "derived_from_tokens"
    assert bool(mx1_ds["cost_is_lower_bound"]) is False
    assert mx1_ds["cost_usd"] == pytest.approx((4000 * 0.1 + 500 * 0.3) / 1_000_000)

    # Non-timeout reported cost=0.0 stays reported
    swe1_ds = df[(df["task_id"] == "swe-task-1") & (df["canonical_model_id"] == "deepseek-flash")].iloc[0]
    assert swe1_ds["cost_source"] == "reported"
    assert swe1_ds["cost_usd"] == pytest.approx(0.0)
    assert bool(swe1_ds["cost_is_lower_bound"]) is False

    # Mapping thinking=None explicitly clears raw non-null effort (e.g. xhigh -> None for deepseek-flash)
    tto1_ds = df[(df["task_id"] == "tto-task-1") & (df["canonical_model_id"] == "deepseek-flash")].iloc[0]
    assert pd.isna(tto1_ds["thinking"])

    # Missing canonical cells must remain NaN in pivot table (never 0) and exclude unmapped None
    piv = df.pivot_table(index="task_id", columns="canonical_model_id", values="pass_rate", aggfunc="first")
    assert set(piv.columns) == {"deepseek-flash", "claude-opus-5-5"}
    assert piv.isna().any().any()

    # Unmapped raw model is preserved with canonical_model_id=None and listed in summary
    unmapped_row = df[df["raw_model_id"] == "raw_unmapped_model"].iloc[0]
    assert pd.isna(unmapped_row["canonical_model_id"])
    assert "raw_unmapped_model" in summary.unmapped_raw_models

    # Strict common intersection contains only tasks covered by both canonical models (tb-task-1, mx-task-1)
    manifest_data = json.loads(out_mf.read_text(encoding="utf-8"))
    assert manifest_data["strict_common_intersection"]["task_ids"] == ["mx-task-1", "tb-task-1"]

    # Leakage assertion checks
    discovery_ids = df[df["split"] == "discovery"]["task_id"].unique().tolist()
    assert_no_split_leakage(discovery_ids, out_mf, allowed_splits={"discovery"})

    holdout_ids = df[df["split"] == "frozen_milestone_holdout"]["task_id"].unique().tolist()
    with pytest.raises(ValueError, match="leakage"):
        assert_no_split_leakage(holdout_ids[:1], out_mf, allowed_splits={"discovery"})

    with pytest.raises(ValueError, match="leakage"):
        assert_no_split_leakage(["nonexistent-task"], out_mf, allowed_splits={"discovery"})


def test_model_mapping_specificity_proxy_flags_and_tamper_detection(tmp_path: Path):
    norm_dir = tmp_path / "normalized"
    recs = [
        NormalizedBenchmarkRecord(
            task_id=f"task-{i}",
            source_benchmark="terminal-bench-4.1",
            group_key=f"terminal-bench-4.1:fam-{i}",
            task_text=f"Task {i}",
            raw_model_id="claude-4-6-opus",
            harness="claude-code" if i % 2 == 0 else "terminus",
            thinking="high" if i % 2 == 0 else None,
            trial_id=f"tr-{i}",
            passed=True,
            failure_type="value_correct",
            input_tokens=100,
            output_tokens=50,
            cached_tokens=0,
            cost_usd=0.01,
            latency_sec=1.0,
        )
        for i in range(6)
    ]
    write_normalized_jsonl(recs, norm_dir / "terminal-bench-4.1.jsonl")

    pricing = tmp_path / "pricing.json"
    pricing.write_text(
        json.dumps({"claude-opus-5-5": {"in": 15.0, "cached_in": 1.5, "out": 75.0}}),
        encoding="utf-8",
    )
    mapping = tmp_path / "model_mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "claude-4-6-opus|claude-code|high": {
                    "canonical_model_id": "claude-opus-5-5",
                    "thinking": "max",
                    "is_proxy": True,
                    "proxy_penalty_usd": 0.008,
                },
                "claude-4-6-opus": {
                    "canonical_model_id": "claude-opus-5-5",
                    "thinking": "none",
                    "is_proxy": True,
                    "proxy_penalty_usd": 0.004,
                },
            }
        ),
        encoding="utf-8",
    )
    out_pq = tmp_path / "out.parquet"
    out_mf = tmp_path / "manifest.json"

    build_unified_dataset(norm_dir, pricing, mapping, out_pq, out_mf, seed=7)
    df = pd.read_parquet(out_pq)

    cc_rows = df[df["harness"] == "claude-code"]
    assert (cc_rows["thinking"] == "max").all()
    assert (cc_rows["proxy_penalty_usd"] == 0.008).all()
    assert cc_rows["is_proxy_mapping"].all()

    term_rows = df[df["harness"] == "terminus"]
    assert (term_rows["thinking"] == "none").all()
    assert (term_rows["proxy_penalty_usd"] == 0.004).all()

    # Tampering task_to_split in manifest must fail payload_sha256 integrity check
    tampered = json.loads(out_mf.read_text(encoding="utf-8"))
    first_tid = next(iter(tampered["task_to_split"]))
    orig_split = tampered["task_to_split"][first_tid]
    new_split = "cv_train" if orig_split != "cv_train" else "discovery"
    tampered["task_to_split"][first_tid] = new_split
    out_mf.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity"):
        assert_no_split_leakage([first_tid], out_mf, allowed_splits={new_split})


def test_run_all_benchmark_adapters_executes_sources_sequentially(tmp_path: Path):
    bdir = tmp_path / "benchmark-data"
    raw_dir = tmp_path / "data" / "raw"

    for src in ("alpha-bench", "beta-bench"):
        sdir = bdir / src
        sdir.mkdir(parents=True)
        (sdir / "download.py").write_text(
            "import argparse, json\n"
            "from pathlib import Path\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--out-dir', type=Path, required=True)\n"
            "p.add_argument('--max-bytes', type=int, default=1024)\n"
            "a = p.parse_args()\n"
            "a.out_dir.mkdir(parents=True, exist_ok=True)\n"
            "(a.out_dir / 'raw.json').write_text(json.dumps({'ok': True}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        (sdir / "convert.py").write_text(
            "import argparse\n"
            "from pathlib import Path\n"
            "from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--raw-dir', type=Path, required=True)\n"
            "p.add_argument('--out-jsonl', type=Path, required=True)\n"
            "a = p.parse_args()\n"
            f"rec = NormalizedBenchmarkRecord(task_id='{src}-1', source_benchmark='{src}', "
            f"group_key='{src}:core', task_text='Solve {src}', raw_model_id='raw_ds', "
            "harness='cli', trial_id='t1', passed=True, failure_type='value_correct')\n"
            "write_normalized_jsonl([rec], a.out_jsonl)\n",
            encoding="utf-8",
        )

    out_paths = run_all_benchmark_adapters(
        benchmark_data_dir=bdir,
        raw_dir=raw_dir,
        sources=["alpha-bench", "beta-bench"],
        python_executable=sys.executable,
    )
    assert out_paths == [
        raw_dir / "normalized" / "alpha-bench.jsonl",
        raw_dir / "normalized" / "beta-bench.jsonl",
    ]
    assert all(p.is_file() for p in out_paths)

    # Also confirm main CLI fuses normalized directory cleanly without --fetch-all
    pricing = tmp_path / "pricing.json"
    pricing.write_text('{"deepseek-flash": {"in": 0.1, "cached_in": 0.02, "out": 0.3}}', encoding="utf-8")
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        '{"raw_ds": {"canonical_model_id": "deepseek-flash", "thinking": null, "is_proxy": false, "proxy_penalty_usd": 0.0}}',
        encoding="utf-8",
    )
    out_pq = tmp_path / "processed" / "fused.parquet"
    out_mf = tmp_path / "manifest.json"
    rc = pipeline_main(
        [
            "--raw-dir",
            str(raw_dir),
            "--pricing",
            str(pricing),
            "--mapping",
            str(mapping),
            "--out-parquet",
            str(out_pq),
            "--out-manifest",
            str(out_mf),
        ]
    )
    assert rc == 0
    assert out_pq.is_file()
    assert out_mf.is_file()


def test_duplicate_canonical_mapping_collision_raises_and_harness_key_disambiguates(tmp_path: Path):
    norm_dir = tmp_path / "normalized"
    recs = [
        NormalizedBenchmarkRecord(
            task_id="swe-1",
            source_benchmark="search-swe",
            group_key="search-swe:repo",
            task_text="Find bug",
            raw_model_id="deepseek/deepseek-v4.1-flash-1017",
            harness="Claude Code",
            thinking="max",
            trial_id="t-cc",
            passed=True,
            failure_type="value_correct",
            input_tokens=1000,
            output_tokens=100,
            cached_tokens=0,
            cost_usd=0.35,
            latency_sec=10.0,
        ),
        NormalizedBenchmarkRecord(
            task_id="swe-1",
            source_benchmark="search-swe",
            group_key="search-swe:repo",
            task_text="Find bug",
            raw_model_id="deepseek/deepseek-v4.1-flash-1017",
            harness="Codex",
            thinking="max",
            trial_id="t-cx",
            passed=False,
            failure_type="other",
            input_tokens=1000,
            output_tokens=100,
            cached_tokens=0,
            cost_usd=0.25,
            latency_sec=12.0,
        ),
    ]
    write_normalized_jsonl(recs, norm_dir / "search-swe.jsonl")

    pricing = tmp_path / "pricing.json"
    pricing.write_text('{"deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6}}', encoding="utf-8")

    # Unqualified mapping collides across harnesses and must fail fast
    colliding_mapping = tmp_path / "colliding_mapping.json"
    colliding_mapping.write_text(
        json.dumps(
            {
                "deepseek/deepseek-v4.1-flash-1017": {
                    "canonical_model_id": "deepseek-flash",
                    "thinking": None,
                    "is_proxy": False,
                    "proxy_penalty_usd": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="collision"):
        build_unified_dataset(
            norm_dir,
            pricing,
            colliding_mapping,
            tmp_path / "collide.parquet",
            tmp_path / "collide_manifest.json",
        )

    # Harness-scoped mapping keeps single canonical entry and leaves other harnesses unmapped (None)
    scoped_mapping = tmp_path / "scoped_mapping.json"
    scoped_mapping.write_text(
        json.dumps(
            {
                "deepseek/deepseek-v4.1-flash-1017|Claude Code": {
                    "canonical_model_id": "deepseek-flash",
                    "thinking": None,
                    "is_proxy": False,
                    "proxy_penalty_usd": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )
    out_pq = tmp_path / "scoped.parquet"
    build_unified_dataset(
        norm_dir,
        pricing,
        scoped_mapping,
        out_pq,
        tmp_path / "scoped_manifest.json",
    )
    df = pd.read_parquet(out_pq)
    can = df[df["canonical_model_id"].notna()]
    assert len(can) == 1
    assert can.iloc[0]["harness"] == "Claude Code"
    assert can.iloc[0]["pass_rate"] == pytest.approx(1.0)
    assert df["canonical_model_id"].isna().sum() == 1


def test_manifest_integrity_rejects_missing_empty_sha_and_splits_tampering(tmp_path: Path):
    norm_dir = tmp_path / "normalized"
    recs = [
        NormalizedBenchmarkRecord(
            task_id=f"t-{i}",
            source_benchmark="terminal-bench-4.1",
            group_key=f"terminal-bench-4.1:g-{i}",
            task_text=f"Task {i}",
            raw_model_id="raw_ds",
            harness="cli",
            trial_id=f"tr-{i}",
            passed=True,
            failure_type="value_correct",
        )
        for i in range(4)
    ]
    write_normalized_jsonl(recs, norm_dir / "tb.jsonl")
    pricing = tmp_path / "pricing.json"
    pricing.write_text('{"deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6}}', encoding="utf-8")
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        '{"raw_ds": {"canonical_model_id": "deepseek-flash", "thinking": null, "is_proxy": false, "proxy_penalty_usd": 0.0}}',
        encoding="utf-8",
    )
    out_mf = tmp_path / "manifest.json"
    build_unified_dataset(norm_dir, pricing, mapping, tmp_path / "out.parquet", out_mf, seed=42)

    base = json.loads(out_mf.read_text(encoding="utf-8"))
    disc_ids = list(base["splits"]["discovery"])
    assert disc_ids

    # 1. Deleting payload_sha256 must fail
    no_sha = {k: v for k, v in base.items() if k != "payload_sha256"}
    no_sha_path = tmp_path / "no_sha.json"
    no_sha_path.write_text(json.dumps(no_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        assert_no_split_leakage(disc_ids, no_sha_path, allowed_splits={"discovery"})

    # 2. Empty payload_sha256 must fail
    empty_sha = {**base, "payload_sha256": ""}
    empty_sha_path = tmp_path / "empty_sha.json"
    empty_sha_path.write_text(json.dumps(empty_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        assert_no_split_leakage(disc_ids, empty_sha_path, allowed_splits={"discovery"})

    # 3. Tampering splits lists without modifying task_to_split must fail
    tampered_splits = json.loads(json.dumps(base))
    moved = tampered_splits["splits"]["frozen_milestone_holdout"][0]
    tampered_splits["splits"]["frozen_milestone_holdout"].remove(moved)
    tampered_splits["splits"]["discovery"].append(moved)
    tampered_splits_path = tmp_path / "tampered_splits.json"
    tampered_splits_path.write_text(json.dumps(tampered_splits), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        assert_no_split_leakage(disc_ids, tampered_splits_path, allowed_splits={"discovery"})
