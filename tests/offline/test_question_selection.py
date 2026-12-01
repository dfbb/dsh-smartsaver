from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from control_plane.config_loader.loader import DecisionModelConfig
from control_plane.jev_client.client import JevDecisionClient, QuestionSpec
from offline.ingest.pipeline import build_unified_dataset
from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl
from offline.selection.selector import (
    SelectionOutput,
    batch_classify_tasks,
    batch_classify_tasks_with_report,
    compute_questions_sha256,
    load_frozen_questions,
    main as selector_main,
    select_top_questions,
)


def _build_synthetic_selection_data(
    tmp_path: Path,
    *,
    n_tasks: int = 120,
    n_questions: int = 20,
    n_informative: int = 2,
    collinear_q2: bool = True,
    seed: int = 42,
) -> tuple[Path, Path, Path]:
    """Create grouped 4-split parquet, manifest, and synthetic Clef probability features."""
    rng = np.random.default_rng(seed)
    norm_dir = tmp_path / "normalized"
    records: list[NormalizedBenchmarkRecord] = []

    sources = ("terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open")
    n_groups = max(24, n_tasks // 3)
    tasks_meta: list[tuple[str, str, str]] = []
    for i in range(n_tasks):
        src = sources[i % len(sources)]
        grp_idx = i % n_groups
        # Keep group_key strictly within a single source_benchmark.
        grp_src = sources[grp_idx % len(sources)]
        gkey = f"{grp_src}:fam-{grp_idx}"
        tid = f"task-{i:03d}"
        tasks_meta.append((tid, grp_src, gkey))

    # Latent task difficulty drivers for q0 and q1 (and optionally extra informative qs).
    latent_signals = rng.normal(0.0, 1.0, size=(n_tasks, max(2, n_informative)))
    score = 1.6 * latent_signals[:, 0] + 1.4 * latent_signals[:, 1]
    if n_informative > 2:
        for k in range(2, n_informative):
            score = score + 0.9 * latent_signals[:, k]
    needs_strong = score > np.median(score)

    for i, (tid, src, gkey) in enumerate(tasks_meta):
        strong_wins = bool(needs_strong[i])
        flash_pass = not strong_wins
        opus_pass = True if strong_wins else bool(rng.random() < 0.85)
        sol_pass = opus_pass

        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=f"Synthetic benchmark task {tid} in {src}.",
                raw_model_id="raw_ds",
                harness="cli",
                trial_id="t1",
                passed=flash_pass,
                failure_type="value_correct" if flash_pass else "other",
                cost_usd=0.01,
            )
        )
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=f"Synthetic benchmark task {tid} in {src}.",
                raw_model_id="raw_opus",
                harness="cli",
                thinking="max",
                trial_id="t1",
                passed=opus_pass,
                failure_type="value_correct" if opus_pass else "other",
                cost_usd=0.25,
            )
        )
        # Keep maxxbench missing for gpt-6.2-sol to exercise NaN matrix cells.
        if src != "maxxbench":
            records.append(
                NormalizedBenchmarkRecord(
                    task_id=tid,
                    source_benchmark=src,
                    group_key=gkey,
                    task_text=f"Synthetic benchmark task {tid} in {src}.",
                    raw_model_id="raw_sol",
                    harness="cli",
                    trial_id="t1",
                    passed=sol_pass,
                    failure_type="value_correct" if sol_pass else "other",
                    cost_usd=0.15,
                )
            )

    for src in sources:
        src_recs = [r for r in records if r.source_benchmark == src]
        if src_recs:
            write_normalized_jsonl(src_recs, norm_dir / f"{src}.jsonl")

    pricing = tmp_path / "pricing.json"
    pricing.write_text(
        json.dumps(
            {
                "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6},
                "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0},
                "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0},
            }
        ),
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "raw_ds": {"canonical_model_id": "deepseek-flash", "thinking": None},
                "raw_opus": {"canonical_model_id": "claude-opus-5-5", "thinking": "max"},
                "raw_sol": {"canonical_model_id": "gpt-6.2-sol", "thinking": None},
            }
        ),
        encoding="utf-8",
    )

    res_pq = tmp_path / "benchmark_results.parquet"
    mf_path = tmp_path / "dataset_split_manifest.json"
    build_unified_dataset(norm_dir, pricing, mapping, res_pq, mf_path, seed=seed)

    # Build Clef feature probabilities for all tasks.
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    feat_data: dict[str, object] = {"task_id": [tid for tid, _, _ in tasks_meta]}
    q_yes_map: dict[int, np.ndarray] = {}
    q_yes_map[0] = np.clip(_sigmoid(1.8 * latent_signals[:, 0]) * 0.9 + 0.05, 0.02, 0.94)
    q_yes_map[1] = np.clip(_sigmoid(1.8 * latent_signals[:, 1]) * 0.9 + 0.05, 0.02, 0.94)

    for q_idx in range(n_questions):
        if q_idx == 0:
            p_yes = q_yes_map[0]
        elif q_idx == 1:
            p_yes = q_yes_map[1]
        elif q_idx == 2 and collinear_q2:
            # Extremely collinear with q0 (r ~ 0.999).
            p_yes = np.clip(q_yes_map[0] + rng.normal(0.0, 0.005, size=n_tasks), 0.02, 0.94)
        elif q_idx < n_informative + (1 if collinear_q2 else 0):
            sig_idx = q_idx - (1 if collinear_q2 else 0)
            p_yes = np.clip(_sigmoid(1.8 * latent_signals[:, sig_idx]) * 0.9 + 0.05, 0.02, 0.94)
        else:
            p_yes = rng.uniform(0.05, 0.90, size=n_tasks)

        p_unclear = rng.uniform(0.01, 0.04, size=n_tasks)
        p_no = np.clip(1.0 - p_yes - p_unclear, 0.01, 0.97)
        total = p_yes + p_no + p_unclear
        feat_data[f"q__q{q_idx}__yes"] = (p_yes / total).astype(float)
        feat_data[f"q__q{q_idx}__no"] = (p_no / total).astype(float)
        feat_data[f"q__q{q_idx}__unclear"] = (p_unclear / total).astype(float)

    feats_pq = tmp_path / "clef_features.parquet"
    pd.DataFrame(feat_data).to_parquet(feats_pq, index=False)
    return feats_pq, res_pq, mf_path


def _cfg() -> DecisionModelConfig:
    return DecisionModelConfig(
        model_id="clef",
        base_url="https://cf.test/ai/run/",
        auth_token="cf-secret-token-should-never-leak",
        llm_type="openai_response",
    )


def test_selector_prunes_collinear_features_and_caps_at_nine(tmp_path: Path):
    feats_pq, res_pq, mf = _build_synthetic_selection_data(
        tmp_path, n_tasks=120, n_questions=20, n_informative=2, collinear_q2=True, seed=42
    )
    cands = [
        QuestionSpec(id=f"q{i}", prompt=f"Q{i}?", options=["yes", "no", "unclear"])
        for i in range(20)
    ]
    out = select_top_questions(
        feats_pq, res_pq, mf, cands, max_questions=9, corr_threshold=0.90, seed=42
    )
    assert isinstance(out, SelectionOutput)
    ids = [q.id for q in out.selected_questions]
    assert 1 <= len(ids) <= 9
    assert "q0" in ids or "q2" in ids
    assert not ("q0" in ids and "q2" in ids)  # Collinearity pruning enforced.
    assert "q1" in ids
    assert len(out.ablation_rows) >= len(ids)
    assert ("q0" in out.collinear_dropped) ^ ("q2" in out.collinear_dropped)
    assert out.cv_summary["split_used"] == "cv_train"
    assert out.cv_summary["selected_cv_auc"] > out.cv_summary["single_best_cv_auc"]
    assert out.cv_summary["selected_cv_auc"] > out.cv_summary["random_baseline_cv_auc"]


def test_selector_caps_at_max_questions_with_many_informative_features(tmp_path: Path):
    feats_pq, res_pq, mf = _build_synthetic_selection_data(
        tmp_path, n_tasks=160, n_questions=18, n_informative=14, collinear_q2=False, seed=7
    )
    cands = [
        QuestionSpec(id=f"q{i}", prompt=f"Signal question {i}?", options=["yes", "no", "unclear"])
        for i in range(18)
    ]
    out_q_path = tmp_path / "questions.json"
    out = select_top_questions(
        feats_pq,
        res_pq,
        mf,
        cands,
        max_questions=9,
        corr_threshold=0.90,
        seed=7,
        out_questions=out_q_path,
    )
    assert 1 <= len(out.selected_questions) <= 9
    assert all("unclear" in q.options for q in out.selected_questions)
    loaded_qs, loaded_sha = load_frozen_questions(out_q_path)
    assert loaded_qs == out.selected_questions
    assert loaded_sha == out.questions_sha256 == compute_questions_sha256(loaded_qs)


def test_selector_enforces_cv_train_only_and_rejects_leakage(tmp_path: Path):
    feats_pq, res_pq, mf = _build_synthetic_selection_data(tmp_path, n_tasks=120, n_questions=10)
    cands = [
        QuestionSpec(id=f"q{i}", prompt=f"Q{i}?", options=["yes", "no", "unclear"])
        for i in range(10)
    ]

    # 1. Poison non-cv_train feature rows with adversarial NaNs; selection must ignore them cleanly.
    feat_df = pd.read_parquet(feats_pq)
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    holdout_ids = set(manifest["splits"]["frozen_milestone_holdout"])
    feat_df.loc[feat_df["task_id"].isin(holdout_ids), "q__q0__yes"] = np.nan
    poisoned_feats = tmp_path / "poisoned_feats.parquet"
    feat_df.to_parquet(poisoned_feats, index=False)
    clean_out = select_top_questions(poisoned_feats, res_pq, mf, cands)
    assert clean_out.cv_summary["n_tasks"] == len(manifest["splits"]["cv_train"])

    # 2. Relabel a holdout task as cv_train in results parquet -> must fail assert_no_split_leakage.
    res_df = pd.read_parquet(res_pq)
    bad_res = res_df.copy()
    first_holdout = sorted(holdout_ids)[0]
    bad_res.loc[bad_res["task_id"] == first_holdout, "split"] = "cv_train"
    bad_res_pq = tmp_path / "bad_results.parquet"
    bad_res.to_parquet(bad_res_pq, index=False)
    with pytest.raises(ValueError, match="leakage|Leakage"):
        select_top_questions(feats_pq, bad_res_pq, mf, cands)

    # 3. Results parquet without any cv_train rows -> must reject.
    no_cv_pq = tmp_path / "no_cv_results.parquet"
    res_df[res_df["split"] != "cv_train"].to_parquet(no_cv_pq, index=False)
    with pytest.raises(ValueError, match="cv_train"):
        select_top_questions(feats_pq, no_cv_pq, mf, cands)

    # 4. Tampered manifest -> must reject.
    bad_mf = tmp_path / "tampered_manifest.json"
    tampered = dict(manifest)
    tampered["payload_sha256"] = "0" * 64
    bad_mf.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity|Manifest"):
        select_top_questions(feats_pq, res_pq, bad_mf, cands)


def test_selector_preserves_nan_and_skips_missing_flash_tasks(tmp_path: Path):
    feats_pq, res_pq, mf = _build_synthetic_selection_data(tmp_path, n_tasks=120, n_questions=10)
    cands = [
        QuestionSpec(id=f"q{i}", prompt=f"Q{i}?", options=["yes", "no", "unclear"])
        for i in range(10)
    ]
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    cv_ids = sorted(manifest["splits"]["cv_train"])
    res_df = pd.read_parquet(res_pq)
    # Remove deepseek-flash for one cv_train task; it must be excluded rather than filled as 0.
    dropped_tid = cv_ids[0]
    masked_res = res_df[
        ~((res_df["task_id"] == dropped_tid) & (res_df["canonical_model_id"] == "deepseek-flash"))
    ].copy()
    masked_res_pq = tmp_path / "masked_results.parquet"
    masked_res.to_parquet(masked_res_pq, index=False)
    out = select_top_questions(feats_pq, masked_res_pq, mf, cands)
    assert out.cv_summary["n_tasks"] == len(cv_ids) - 1


def test_frozen_questions_hash_order_sensitivity_and_tamper_detection(tmp_path: Path):
    q_a = QuestionSpec(id="qa", prompt="Question A?", options=["yes", "no", "unclear"])
    q_b = QuestionSpec(id="qb", prompt="Question B?", options=["yes", "no", "unclear"])
    assert compute_questions_sha256([q_a, q_b]) == compute_questions_sha256([q_a, q_b])
    assert compute_questions_sha256([q_a, q_b]) != compute_questions_sha256([q_b, q_a])

    q_file = tmp_path / "questions.json"
    q_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "questions": [q_a.model_dump(), q_b.model_dump()],
                "questions_sha256": compute_questions_sha256([q_b, q_a]),  # Wrong order hash!
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sha256|checksum|hash"):
        load_frozen_questions(q_file)


@pytest.mark.asyncio
async def test_batch_classify_tasks_incremental_merge_and_rewritten_prompt(tmp_path: Path):
    _, res_pq, _ = _build_synthetic_selection_data(tmp_path, n_tasks=6, n_questions=4)
    # Limit results to 6 unique tasks cleanly.
    res_df = pd.read_parquet(res_pq)
    task_ids = sorted(res_df["task_id"].unique().tolist())

    q0 = QuestionSpec(id="q0", prompt="Question 0?", options=["yes", "no", "unclear"])
    q1 = QuestionSpec(id="q1", prompt="Question 1?", options=["yes", "no", "unclear"])

    out_features = tmp_path / "clef_features.parquet"
    # Pre-populate q0 + a legacy column without metadata hashes.
    pd.DataFrame(
        {
            "task_id": task_ids,
            "q__q_legacy__yes": [0.42] * len(task_ids),
            "q__q0__yes": [0.8] * len(task_ids),
            "q__q0__no": [0.1] * len(task_ids),
            "q__q0__unclear": [0.1] * len(task_ids),
        }
    ).to_parquet(out_features, index=False)

    requested_qids: list[list[str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        qids = list(body["questions"].keys())
        requested_qids.append(qids)
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "model": "clef",
                    "answers": {
                        qid: {
                            "type": "choice",
                            "choice": "yes",
                            "probabilities": {"yes": 0.7, "no": 0.2, "unclear": 0.1},
                        }
                        for qid in qids
                    },
                },
            },
        )

    client = JevDecisionClient(
        _cfg(),
        timeout_sec=5.0,
        transport=httpx.MockTransport(handler),
    )
    returned_path = await batch_classify_tasks(
        res_pq, [q0, q1], client, out_features, merge_existing=True, concurrency=4
    )
    assert returned_path == out_features
    # Zero redundant calls for q0!
    assert len(requested_qids) == len(task_ids)
    assert all(qids == ["q1"] for qids in requested_qids)

    merged_df = pd.read_parquet(out_features)
    assert merged_df["q__q_legacy__yes"].tolist() == pytest.approx([0.42] * len(task_ids))
    assert merged_df["q__q0__yes"].tolist() == pytest.approx([0.8] * len(task_ids))
    assert merged_df["q__q1__yes"].tolist() == pytest.approx([0.7] * len(task_ids))

    # Rewriting q1 prompt with the same id must trigger recomputation of q1 only, still skipping q0.
    requested_qids.clear()
    q1_v2 = QuestionSpec(id="q1", prompt="Rewritten Question 1?", options=["yes", "no", "unclear"])
    await batch_classify_tasks(
        res_pq, [q0, q1_v2], client, out_features, merge_existing=True, concurrency=4
    )
    assert len(requested_qids) == len(task_ids)
    assert all(qids == ["q1"] for qids in requested_qids)


@pytest.mark.asyncio
async def test_batch_classify_tasks_chunking_retries_and_failure_gate(tmp_path: Path):
    _, res_pq, _ = _build_synthetic_selection_data(tmp_path, n_tasks=4, n_questions=4)
    questions = [
        QuestionSpec(id=f"q{i}", prompt=f"Question {i}?", options=["yes", "no", "unclear"])
        for i in range(12)
    ]

    # 1. Recover cleanly from transient ReadTimeout / 503 on first attempt per chunk.
    attempts_by_key: dict[tuple[str, tuple[str, ...]], int] = {}

    def flaky_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        qids = tuple(body["questions"].keys())
        key = (body["state"], qids)
        attempts_by_key[key] = attempts_by_key.get(key, 0) + 1
        if attempts_by_key[key] == 1 and len(qids) == 9:
            return httpx.Response(503, text="cf-secret-token-should-never-leak")
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "model": "clef",
                    "answers": {
                        qid: {
                            "type": "choice",
                            "choice": "no",
                            "probabilities": {"yes": 0.2, "no": 0.7, "unclear": 0.1},
                        }
                        for qid in qids
                    },
                },
            },
        )

    out_ok = tmp_path / "ok_features.parquet"
    client_ok = JevDecisionClient(
        _cfg(), timeout_sec=5.0, transport=httpx.MockTransport(flaky_handler)
    )
    report = await batch_classify_tasks_with_report(
        res_pq,
        questions,
        client_ok,
        out_ok,
        merge_existing=False,
        clef_chunk_size=9,
        concurrency=4,
        max_attempts=3,
        retry_base_delay_sec=0.0,
    )
    # 4 tasks x 2 chunks ([9, 3]) = 8 logical requests; 4 retries on the 9-question chunks.
    assert report.logical_requests == 8
    assert report.retries == 4
    assert report.failed_requests == 0
    assert report.failure_rate == 0.0
    df_ok = pd.read_parquet(out_ok)
    assert len(df_ok) == 4
    assert not df_ok[[f"q__q{i}__yes" for i in range(12)]].isna().any().any()

    # 2. Permanent failure exceeding 0.5% threshold must raise without leaking secrets and save partial NaNs.
    def always_fail_first_task(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        qids = list(body["questions"].keys())
        if "task-000" in body["state"]:
            return httpx.Response(502, text="bad gateway cf-secret-token-should-never-leak")
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "model": "clef",
                    "answers": {
                        qid: {
                            "type": "choice",
                            "choice": "no",
                            "probabilities": {"yes": 0.2, "no": 0.7, "unclear": 0.1},
                        }
                        for qid in qids
                    },
                },
            },
        )

    out_partial = tmp_path / "partial_features.parquet"
    client_fail = JevDecisionClient(
        _cfg(), timeout_sec=5.0, transport=httpx.MockTransport(always_fail_first_task)
    )
    with pytest.raises(RuntimeError, match="failure rate") as exc_info:
        await batch_classify_tasks_with_report(
            res_pq,
            questions[:3],
            client_fail,
            out_partial,
            merge_existing=False,
            clef_chunk_size=9,
            concurrency=2,
            max_attempts=2,
            max_failure_rate=0.005,
            retry_base_delay_sec=0.0,
        )
    assert "cf-secret-token" not in str(exc_info.value)
    assert "cf.test" not in str(exc_info.value)
    partial_df = pd.read_parquet(out_partial).set_index("task_id")
    assert pd.isna(partial_df.loc["task-000", "q__q0__yes"])
    assert partial_df.loc["task-001", "q__q0__yes"] == pytest.approx(0.2)


def test_selector_cli_skip_classify_end_to_end(tmp_path: Path):
    feats_pq, res_pq, mf = _build_synthetic_selection_data(tmp_path, n_tasks=120, n_questions=15)
    cands_path = tmp_path / "candidates.json"
    cands_path.write_text(
        json.dumps(
            [
                {"id": f"q{i}", "prompt": f"Question {i}?", "options": ["yes", "no", "unclear"]}
                for i in range(15)
            ]
        ),
        encoding="utf-8",
    )
    out_q = tmp_path / "questions.json"
    rc = selector_main(
        [
            "--results",
            str(res_pq),
            "--manifest",
            str(mf),
            "--candidates",
            str(cands_path),
            "--out-features",
            str(feats_pq),
            "--out-questions",
            str(out_q),
            "--skip-classify",
        ]
    )
    assert rc == 0
    qs, sha = load_frozen_questions(out_q)
    assert 1 <= len(qs) <= 9
    assert len(sha) == 64


@pytest.mark.asyncio
async def test_batch_classify_duck_typed_client_is_open_and_all_nan_feature_column(tmp_path: Path):
    from control_plane.jev_client import (
        DecisionResult,
        compute_questions_sha256 as cp_compute_sha,
        load_frozen_questions as cp_load_frozen,
    )

    assert cp_compute_sha is compute_questions_sha256
    assert cp_load_frozen is load_frozen_questions

    def _ok_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        qids = list(body["questions"].keys())
        return httpx.Response(
            200,
            json={
                "answers": {
                    qid: {"yes": 0.6, "no": 0.3, "unclear": 0.1}
                    for qid in qids
                }
            },
        )

    real_client = JevDecisionClient(_cfg(), transport=httpx.MockTransport(_ok_handler))
    assert real_client.is_open is False
    async with real_client:
        assert real_client.is_open is True
    assert real_client.is_open is False

    # Minimal duck-typed client without _client, is_open, or __aenter__/__aexit__.
    class MinimalDuckClient:
        def __init__(self) -> None:
            self.calls = 0

        async def classify_once(
            self,
            packet_text: str,
            questions: list[QuestionSpec],
            *,
            allow_candidate_batch: bool = False,
        ) -> DecisionResult:
            self.calls += 1
            return DecisionResult(
                probabilities={
                    q.id: {"yes": 0.6, "no": 0.3, "unclear": 0.1}
                    for q in questions
                },
                latency_ms=1.0,
                classifier_cost_usd=0.0002,
                raw_question_count=len(questions),
            )

    feats_pq, res_pq, mf = _build_synthetic_selection_data(tmp_path, n_tasks=90, n_questions=5)
    qs = [
        QuestionSpec(id=f"q{i}", prompt=f"Q{i}?", options=["yes", "no", "unclear"])
        for i in range(5)
    ]
    duck = MinimalDuckClient()
    duck_out = tmp_path / "duck_features.parquet"
    rep = await batch_classify_tasks_with_report(
        res_pq, qs[:2], duck, duck_out, merge_existing=False, concurrency=2  # type: ignore[arg-type]
    )
    assert rep.failed_requests == 0
    assert duck.calls == rep.logical_requests

    # All-NaN feature column during select_top_questions must run cleanly under -W error.
    feat_df = pd.read_parquet(feats_pq)
    feat_df["q__q0__yes"] = np.nan
    nan_feats_pq = tmp_path / "all_nan_col_features.parquet"
    feat_df.to_parquet(nan_feats_pq, index=False)

    out = select_top_questions(
        nan_feats_pq, res_pq, mf, qs, max_questions=4, corr_threshold=0.90, seed=42
    )
    assert 1 <= len(out.selected_questions) <= 4
