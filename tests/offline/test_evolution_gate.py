from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from control_plane.jev_client.client import DecisionResult, QuestionSpec
from control_plane.jev_client.questions import compute_questions_sha256
from control_plane.policy_engine.engine import compute_bundle_sha256
from control_plane.rollout.controller import RolloutController
from control_plane.storage.db import ActiveRolloutState, SQLiteStore
from offline.evolution.gate import (
    EvolutionGateDecision,
    ensure_candidate_question_features,
    evaluate_evolution_gate,
    promote_if_passed,
    validate_evolution_questions,
)
from offline.evolution.misroute_miner import (
    MisroutePacketSummary,
    _write_json_atomic,
    mine_misroute_packet,
)
from offline.ingest.pipeline import build_unified_dataset
from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl
from offline.selection.selector import batch_classify_tasks


def _pricing() -> dict[str, dict[str, float]]:
    return {
        "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
        "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0, "cache_write": 6.25},
        "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0},
    }


def _build_dataset_fixtures(
    tmp_path: Path,
    *,
    n_tasks: int = 80,
    seed: int = 17,
) -> tuple[Path, Path, Path, list[QuestionSpec], Path]:
    norm_dir = tmp_path / "normalized"
    records: list[NormalizedBenchmarkRecord] = []
    sources = ("terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open")
    n_groups = 20

    task_meta: list[tuple[str, str, str, bool]] = []
    for idx in range(n_tasks):
        grp_idx = idx % n_groups
        src = sources[grp_idx % len(sources)]
        gkey = f"{src}:grp-{grp_idx}"
        tid = f"evo-task-{idx:03d}"
        is_hard = (grp_idx % 2) == 1
        task_meta.append((tid, src, gkey, is_hard))

    for tid, src, gkey, is_hard in task_meta:
        flash_pass = not is_hard
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=(
                    f"Hard architectural migration task for {tid}"
                    if is_hard
                    else f"Simple typo fix task for {tid}"
                ),
                raw_model_id="raw_ds",
                harness="cli",
                trial_id="t1",
                passed=flash_pass,
                failure_type="value_correct" if flash_pass else "other",
                cost_usd=0.25,
                latency_sec=20.0,
            )
        )
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=(
                    f"Hard architectural migration task for {tid}"
                    if is_hard
                    else f"Simple typo fix task for {tid}"
                ),
                raw_model_id="raw_opus",
                harness="cli",
                thinking="max",
                trial_id="t1",
                passed=True,
                failure_type="value_correct",
                cost_usd=15.0,
                latency_sec=90.0,
            )
        )

    for src in sources:
        write_normalized_jsonl(
            [r for r in records if r.source_benchmark == src],
            norm_dir / f"{src}.jsonl",
        )

    pricing_path = tmp_path / "pricing_table.json"
    pricing_path.write_text(json.dumps(_pricing()), encoding="utf-8")

    mapping_path = tmp_path / "model_mapping.json"
    mapping_path.write_text(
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
                    "is_proxy": False,
                    "proxy_penalty_usd": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )

    res_pq = tmp_path / "benchmark_results.parquet"
    mf_path = tmp_path / "dataset_split_manifest.json"
    build_unified_dataset(norm_dir, pricing_path, mapping_path, res_pq, mf_path, seed=seed)

    questions = [
        QuestionSpec(
            id="q_arch",
            prompt="Does this task require multi-module architectural changes?",
            options=["yes", "no", "unclear"],
        ),
        QuestionSpec(
            id="q_style",
            prompt="Does this task specify strict output formatting rules?",
            options=["yes", "no", "unclear"],
        ),
    ]

    feat_rows: list[dict[str, Any]] = []
    for tid, _src, _gkey, is_hard in task_meta:
        feat_rows.append(
            {
                "task_id": tid,
                "q__q_arch__yes": 0.90 if is_hard else 0.08,
                "q__q_arch__no": 0.07 if is_hard else 0.89,
                "q__q_arch__unclear": 0.03,
                "q__q_style__yes": 0.20,
                "q__q_style__no": 0.75,
                "q__q_style__unclear": 0.05,
            }
        )
    feat_pq = tmp_path / "clef_features.parquet"
    pd.DataFrame(feat_rows).to_parquet(feat_pq, index=False)
    return res_pq, feat_pq, mf_path, questions, pricing_path


def _write_policy_bundle(
    bundle_dir: Path,
    *,
    policy_version: str,
    questions: list[QuestionSpec],
    mode: str,
    classifier_cost_usd: float = 0.0002,
    raw_questions_override: list[dict[str, Any]] | None = None,
) -> str:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    effective_questions = questions
    if raw_questions_override is not None:
        raw_qs_list = raw_questions_override
        canonical = json.dumps(
            raw_qs_list,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        import hashlib

        q_sha = hashlib.sha256(canonical).hexdigest()
    else:
        raw_qs_list = [q.model_dump() for q in effective_questions]
        q_sha = compute_questions_sha256(effective_questions)

    (bundle_dir / "questions.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "questions": raw_qs_list,
                "questions_sha256": q_sha,
            }
        ),
        encoding="utf-8",
    )

    n_features = sum(len(q.get("options", [])) for q in raw_qs_list)
    X = np.zeros((10, n_features), dtype=np.float64)
    # Feature index 0 is q__q_arch__yes
    X[:5, 0] = 0.90
    X[5:, 0] = 0.08
    y = np.array([1] * 5 + [0] * 5, dtype=int)
    tree = DecisionTreeClassifier(max_depth=1, random_state=7).fit(X, y)
    hard_leaf = int(tree.apply(X[:1])[0])
    easy_leaf = int(tree.apply(X[5:6])[0])

    # Active actions order: ["claude-opus-5-5|max", "deepseek-flash|null"]
    if mode == "always_strong":
        leaf_posteriors = {
            hard_leaf: np.array([0.99, 0.05], dtype=np.float64),
            easy_leaf: np.array([0.99, 0.05], dtype=np.float64),
        }
    elif mode == "always_flash_bad":
        leaf_posteriors = {
            hard_leaf: np.array([0.99, 0.99], dtype=np.float64),
            easy_leaf: np.array([0.99, 0.99], dtype=np.float64),
        }
    elif mode == "adaptive_good":
        leaf_posteriors = {
            hard_leaf: np.array([0.99, 0.05], dtype=np.float64),
            easy_leaf: np.array([0.99, 0.99], dtype=np.float64),
        }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    model_path = bundle_dir / "model.joblib"
    joblib.dump(
        {
            "family": "sparse_tree_1_2",
            "estimator": tree,
            "leaf_posteriors": leaf_posteriors,
            "priors": np.array([0.99, 0.50], dtype=np.float64),
        },
        model_path,
        compress=0,
    )

    policy_doc: dict[str, Any] = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "active_actions": ["claude-opus-5-5|max", "deepseek-flash|null"],
        "strong_anchor_action": "claude-opus-5-5|max",
        "flash_anchor_action": "deepseek-flash|null",
        "critical_question_ids": [raw_qs_list[0]["id"]],
        "proxy_penalties": {},
        "alias_table": {},
        "expected_task_costs_usd": {
            "claude-opus-5-5|max": 15.0,
            "deepseek-flash|null": 0.25,
        },
        "expected_latencies_sec": {
            "claude-opus-5-5|max": 90.0,
            "deepseek-flash|null": 20.0,
        },
        "classifier_cost_usd": float(classifier_cost_usd),
        "offline_rework_cost_usd": 60.0,
        "cache_control_config": {},
        "pricing_table": _pricing(),
        "questions_sha256": q_sha,
    }
    bundle_sha = compute_bundle_sha256(policy_doc, q_sha, model_path.read_bytes())
    policy_doc["bundle_sha256"] = bundle_sha
    (bundle_dir / "routing_policy.json").write_text(json.dumps(policy_doc), encoding="utf-8")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "policy_version": policy_version,
                "bundle_sha256": bundle_sha,
                "questions_sha256": q_sha,
            }
        ),
        encoding="utf-8",
    )
    return bundle_sha


def _build_gate_fixtures(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    res_pq, feat_pq, mf_path, questions, _pricing_path = _build_dataset_fixtures(tmp_path)
    stable = tmp_path / "bundles" / "v1"
    cand_bad = tmp_path / "bundles" / "v2_bad"
    cand_good = tmp_path / "bundles" / "v2_good"
    _write_policy_bundle(stable, policy_version="v1", questions=questions, mode="always_strong")
    _write_policy_bundle(cand_bad, policy_version="v2_bad", questions=questions, mode="always_flash_bad")
    _write_policy_bundle(cand_good, policy_version="v2_good", questions=questions, mode="adaptive_good")
    return cand_bad, cand_good, stable, res_pq, feat_pq, mf_path


def test_evolution_gate_hard_blocks_frozen_milestone_holdout(tmp_path: Path):
    with pytest.raises(ValueError, match="leakage|frozen_milestone_holdout"):
        evaluate_evolution_gate(
            candidate_bundle=tmp_path / "v2",
            stable_bundle=tmp_path / "v1",
            results_pq=tmp_path / "r.parquet",
            features_pq=tmp_path / "f.parquet",
            manifest_path=tmp_path / "m.json",
            eval_split="frozen_milestone_holdout",
        )

    for forbidden in ("cv_train", "discovery", "all"):
        with pytest.raises(ValueError, match="leakage"):
            evaluate_evolution_gate(
                candidate_bundle=tmp_path / "v2",
                stable_bundle=tmp_path / "v1",
                results_pq=tmp_path / "r.parquet",
                features_pq=tmp_path / "f.parquet",
                manifest_path=tmp_path / "m.json",
                eval_split=forbidden,
            )


def test_evolution_gate_rejects_accuracy_regression_and_accepts_pareto_improvement(tmp_path: Path):
    cand_bad, cand_good, stable, res_pq, feat_pq, mf = _build_gate_fixtures(tmp_path)

    bad_decision = evaluate_evolution_gate(cand_bad, stable, res_pq, feat_pq, mf)
    assert isinstance(bad_decision, EvolutionGateDecision)
    assert bad_decision.approved is False
    assert bad_decision.accuracy_delta_pp < 0.0
    assert "accuracy" in bad_decision.reason.lower()

    good_decision = evaluate_evolution_gate(cand_good, stable, res_pq, feat_pq, mf)
    assert good_decision.approved is True
    assert good_decision.eval_split == "auto_gate_val"
    assert good_decision.accuracy_delta_pp >= 0.0
    assert good_decision.candidate_cost_per_success < good_decision.stable_cost_per_success
    assert good_decision.utility_gain >= 0.01
    assert good_decision.candidate_question_count == 2

    # Identical stable bundle should NOT pass min_utility_gain=0.01
    clone_decision = evaluate_evolution_gate(stable, stable, res_pq, feat_pq, mf)
    assert clone_decision.approved is False
    assert clone_decision.utility_gain == pytest.approx(0.0, abs=1e-9)

    # Bloated classifier_cost_usd must be included and reject cost regression
    res_pq2, feat_pq2, mf2, qs2, _ = _build_dataset_fixtures(tmp_path / "clf_cost_2")
    stable2 = tmp_path / "clf_cost_2" / "v1"
    cand_expensive_clf = tmp_path / "clf_cost_2" / "v2_clf"
    _write_policy_bundle(stable2, policy_version="v1", questions=qs2, mode="always_strong", classifier_cost_usd=0.0002)
    _write_policy_bundle(
        cand_expensive_clf,
        policy_version="v2_clf",
        questions=qs2,
        mode="adaptive_good",
        classifier_cost_usd=20.0,
    )
    expensive_dec = evaluate_evolution_gate(cand_expensive_clf, stable2, res_pq2, feat_pq2, mf2)
    assert expensive_dec.approved is False
    assert expensive_dec.candidate_cost_per_success > expensive_dec.stable_cost_per_success


def test_evolution_gate_rejects_invalid_candidate_questions_and_local_leakage(tmp_path: Path):
    _, cand_good, stable, res_pq, feat_pq, mf = _build_gate_fixtures(tmp_path)

    # > 9 questions rejected
    too_many_qs = [
        QuestionSpec(id=f"q_{i}", prompt=f"Question number {i}?", options=["yes", "no", "unclear"])
        for i in range(10)
    ]
    cand_10 = tmp_path / "bundles" / "v2_10q"
    _write_policy_bundle(cand_10, policy_version="v2_10q", questions=too_many_qs, mode="adaptive_good")
    with pytest.raises(ValueError, match="1\\.\\.9|<= 9|at most 9"):
        evaluate_evolution_gate(cand_10, stable, res_pq, feat_pq, mf)

    # Missing 'unclear' rejected
    cand_no_unclear = tmp_path / "bundles" / "v2_no_unclear"
    _write_policy_bundle(
        cand_no_unclear,
        policy_version="v2_no_unclear",
        questions=[],
        mode="adaptive_good",
        raw_questions_override=[
            {"id": "q_arch", "prompt": "Needs arch?", "options": ["yes", "no"]}
        ],
    )
    with pytest.raises(ValueError, match="unclear"):
        evaluate_evolution_gate(cand_no_unclear, stable, res_pq, feat_pq, mf)

    # local_regression_pq containing a frozen_milestone_holdout task_id must raise ValueError("leakage...")
    mf_obj = json.loads(mf.read_text(encoding="utf-8"))
    holdout_tid = mf_obj["splits"]["frozen_milestone_holdout"][0]
    res_df = pd.read_parquet(res_pq)
    leaked_local = res_df[res_df["task_id"] == holdout_tid].copy()
    leaked_pq = tmp_path / "leaked_local.parquet"
    leaked_local.to_parquet(leaked_pq, index=False)
    with pytest.raises(ValueError, match="leakage|frozen_milestone_holdout"):
        evaluate_evolution_gate(
            cand_good,
            stable,
            res_pq,
            feat_pq,
            mf,
            local_regression_pq=leaked_pq,
        )


def test_mine_misroute_packet_filters_sidecar_routed_joins_probs_and_redacts_secrets(tmp_path: Path):
    db_path = tmp_path / "telemetry.sqlite"
    store = SQLiteStore(db_path)

    probs_v1 = {
        "q_arch": {"yes": 0.15, "no": 0.75, "unclear": 0.10},
        "q_style": {"yes": 0.10, "no": 0.85, "unclear": 0.05},
    }
    for idx in range(1, 8):
        store.insert_routing_decision(
            trace_id=f"tr-{idx}",
            session_id=f"sess-{idx}",
            rollout_id="r1",
            policy_version="v1",
            bucket="stable",
            selected_model="deepseek-flash" if idx != 2 else "claude-opus-5-5",
            thinking=None if idx != 2 else "max",
            decision_reason="expected_loss_min" if idx != 2 else "fail_closed_unclear",
            clef_called=True,
            clef_probs=probs_v1,
            classifier_cost_usd=0.0002,
            created_at=100.0 + idx,
        )

    # 1. Clean sidecar_routed event (not misrouted)
    store.insert_telemetry_event(
        trace_id="tr-1",
        session_id="sess-1",
        policy_version="v1",
        bucket="stable",
        route_source="sidecar_routed",
        selected_model="deepseek-flash",
        execution_cost_usd=0.05,
        classifier_cost_usd=0.0002,
        cache_hit_ratio=0.85,
        created_at=101.0,
    )
    # 2. sidecar_routed with escalated=True + secret in extra + cache break
    store.insert_telemetry_event(
        trace_id="tr-2",
        session_id="sess-2",
        policy_version="v1",
        bucket="stable",
        route_source="sidecar_routed",
        selected_model="claude-opus-5-5",
        thinking="max",
        execution_cost_usd=1.20,
        classifier_cost_usd=0.0002,
        cache_hit_ratio=0.40,
        cache_break_count=2,
        cache_break_wasted_usd=0.18,
        extra={
            "escalated": True,
            "note": "Authorization: Bearer supersecret-token-1234567890 and sk-ant-secretkey1234567890",
        },
        created_at=102.0,
    )
    # 3. sidecar_routed with retry_count>=2
    store.insert_telemetry_event(
        trace_id="tr-3",
        session_id="sess-3",
        policy_version="v1",
        bucket="stable",
        route_source="sidecar_routed",
        selected_model="deepseek-flash",
        execution_cost_usd=0.12,
        classifier_cost_usd=0.0002,
        extra={"retry_count": 2},
        created_at=103.0,
    )
    # 4. sidecar_routed with tool_error_count>=2
    store.insert_telemetry_event(
        trace_id="tr-4",
        session_id="sess-4",
        policy_version="v1",
        bucket="stable",
        route_source="sidecar_routed",
        selected_model="deepseek-flash",
        execution_cost_usd=0.10,
        classifier_cost_usd=0.0002,
        extra={"tool_error_count": 3},
        created_at=104.0,
    )
    # 5. sidecar_routed with user_correction_signal=True
    store.insert_telemetry_event(
        trace_id="tr-5",
        session_id="sess-5",
        policy_version="v1",
        bucket="stable",
        route_source="sidecar_routed",
        selected_model="deepseek-flash",
        execution_cost_usd=0.11,
        classifier_cost_usd=0.0002,
        extra={"user_correction_signal": True},
        created_at=105.0,
    )
    # 6. Excluded sources (must NEVER appear in misroute packet or sidecar_routed counts)
    store.insert_telemetry_event(
        trace_id="tr-override",
        session_id="sess-ov",
        route_source="manual_override",
        selected_model="claude-opus-5-5",
        misroute_suspected=True,
        fallback_triggered=True,
        extra={"escalated": True},
        created_at=106.0,
    )
    store.insert_telemetry_event(
        trace_id="tr-fallback",
        session_id="sess-fb",
        route_source="sidecar_fallback",
        selected_model="claude-opus-5-5",
        fallback_triggered=True,
        extra={"retry_count": 4},
        created_at=107.0,
    )
    store.insert_telemetry_event(
        trace_id="tr-failclosed",
        session_id="sess-fc",
        route_source="plugin_fail_closed",
        selected_model="claude-opus-5-5",
        misroute_suspected=True,
        created_at=108.0,
    )
    store.close()

    out_pkt = tmp_path / "misroute_packet.json"
    summary = mine_misroute_packet(db_path, min_new_events=10, out_packet=out_pkt)
    assert isinstance(summary, MisroutePacketSummary)
    assert summary.total_sidecar_events == 5
    assert summary.misroute_count == 4
    assert summary.meets_min_threshold is False
    assert summary.cache_break_events == 1
    assert summary.by_model_counts == {"claude-opus-5-5": 1, "deepseek-flash": 4}
    assert summary.out_packet == out_pkt
    assert out_pkt.is_file()

    # Trace IDs must include tr-2..tr-5 and exclude tr-1 + non-sidecar_routed events
    sample_ids = {s.trace_id for s in summary.samples}
    assert sample_ids == {"tr-2", "tr-3", "tr-4", "tr-5"}
    tr2 = next(s for s in summary.samples if s.trace_id == "tr-2")
    assert tr2.clef_probs == probs_v1
    assert tr2.cache_break_count == 2
    assert tr2.cache_break_wasted_usd == pytest.approx(0.18)
    assert tr2.decision_reason == "fail_closed_unclear"

    packet_text = out_pkt.read_text(encoding="utf-8")
    assert "supersecret-token-1234567890" not in packet_text
    assert "sk-ant-secretkey1234567890" not in packet_text
    assert "[REDACTED]" in packet_text

    summary_met = mine_misroute_packet(db_path, min_new_events=5)
    assert summary_met.meets_min_threshold is True
    assert summary_met.out_packet is None

    # Test since_ts filter + orphan telemetry row without routing_decisions
    store_orphan = SQLiteStore(db_path)
    store_orphan.insert_telemetry_event(
        trace_id="tr-orphan",
        session_id="sess-orphan",
        policy_version="v1",
        bucket="stable",
        route_source="sidecar_routed",
        selected_model="deepseek-flash",
        misroute_suspected=True,
        created_at=200.0,
    )
    store_orphan.close()
    since_summary = mine_misroute_packet(db_path, min_new_events=1, since_ts=150.0)
    assert since_summary.total_sidecar_events == 1
    assert since_summary.misroute_count == 1
    assert since_summary.samples[0].trace_id == "tr-orphan"
    assert since_summary.samples[0].clef_probs == {}


def test_evolution_gate_supports_local_regression_revised_questions_and_rejects_tamper(tmp_path: Path):
    _, cand_good, stable, res_pq, feat_pq, mf = _build_gate_fixtures(tmp_path)

    # Revised question set (different from stable's [q_arch, q_style]) evaluated cleanly
    revised_qs = [
        QuestionSpec(
            id="q_arch",
            prompt="Does this task require multi-module architectural changes?",
            options=["yes", "no", "unclear"],
        ),
        QuestionSpec(
            id="q_conc",
            prompt="Does this task alter concurrency or state locks?",
            options=["yes", "no", "unclear"],
        ),
    ]
    feat_df = pd.read_parquet(feat_pq)
    feat_df["q__q_conc__yes"] = 0.15
    feat_df["q__q_conc__no"] = 0.80
    feat_df["q__q_conc__unclear"] = 0.05
    feat_revised_pq = tmp_path / "feat_revised.parquet"
    feat_df.to_parquet(feat_revised_pq, index=False)

    cand_revised = tmp_path / "bundles" / "v3_revised"
    _write_policy_bundle(cand_revised, policy_version="v3_revised", questions=revised_qs, mode="adaptive_good")

    # Local regression fixture where adaptive_good saves cost at equal pass rate
    local_pq = tmp_path / "local_reg.parquet"
    local_feat_pq = tmp_path / "local_reg_feat.parquet"
    local_rows = [
        {
            "task_id": "local-real-001",
            "source_benchmark": "local-telemetry",
            "group_key": "local:grp-0",
            "task_text": "Fix simple formatting bug",
            "canonical_model_id": "deepseek-flash",
            "thinking": None,
            "harness": "dsh",
            "n_trials": 1,
            "pass_rate": 1.0,
            "failure_type": "value_correct",
            "input_tokens": None,
            "output_tokens": None,
            "cached_tokens": None,
            "cost_usd": 0.10,
            "cost_source": "reported",
            "cost_is_lower_bound": False,
            "latency_sec": 5.0,
            "is_proxy_mapping": False,
            "proxy_penalty_usd": 0.0,
            "split": "auto_gate_val",
        },
        {
            "task_id": "local-real-001",
            "source_benchmark": "local-telemetry",
            "group_key": "local:grp-0",
            "task_text": "Fix simple formatting bug",
            "canonical_model_id": "claude-opus-5-5",
            "thinking": "max",
            "harness": "dsh",
            "n_trials": 1,
            "pass_rate": 1.0,
            "failure_type": "value_correct",
            "input_tokens": None,
            "output_tokens": None,
            "cached_tokens": None,
            "cost_usd": 12.0,
            "cost_source": "reported",
            "cost_is_lower_bound": False,
            "latency_sec": 25.0,
            "is_proxy_mapping": False,
            "proxy_penalty_usd": 0.0,
            "split": "auto_gate_val",
        },
    ]
    pd.DataFrame(local_rows).to_parquet(local_pq, index=False)
    pd.DataFrame(
        [
            {
                "task_id": "local-real-001",
                "q__q_arch__yes": 0.05,
                "q__q_arch__no": 0.90,
                "q__q_arch__unclear": 0.05,
                "q__q_style__yes": 0.10,
                "q__q_style__no": 0.85,
                "q__q_style__unclear": 0.05,
                "q__q_conc__yes": 0.10,
                "q__q_conc__no": 0.85,
                "q__q_conc__unclear": 0.05,
            }
        ]
    ).to_parquet(local_feat_pq, index=False)

    dec = evaluate_evolution_gate(
        cand_revised,
        stable,
        res_pq,
        feat_revised_pq,
        mf,
        local_regression_pq=local_pq,
        local_regression_features_pq=local_feat_pq,
    )
    assert dec.approved is True
    assert dec.n_eval_tasks > 1

    # Tampered candidate bundle checksum must raise ValueError
    tampered_dir = tmp_path / "bundles" / "v3_tampered"
    tampered_dir.mkdir(parents=True)
    for item in cand_good.iterdir():
        (tampered_dir / item.name).write_bytes(item.read_bytes())
    policy_doc = json.loads((tampered_dir / "routing_policy.json").read_text(encoding="utf-8"))
    policy_doc["classifier_cost_usd"] = 0.0
    (tampered_dir / "routing_policy.json").write_text(json.dumps(policy_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum|sha256"):
        evaluate_evolution_gate(tampered_dir, stable, res_pq, feat_pq, mf)


def test_evolution_gate_rejects_nan_or_out_of_range_features_and_local_split_column_leakage(tmp_path: Path):
    _, cand_good, stable, res_pq, feat_pq, mf = _build_gate_fixtures(tmp_path)
    mf_obj = json.loads(mf.read_text(encoding="utf-8"))
    val_tid = mf_obj["splits"]["auto_gate_val"][0]

    # Finding 1a: NaN cell in features_pq must raise ValueError instead of silently fail-closing
    feat_nan_df = pd.read_parquet(feat_pq)
    feat_nan_df.loc[feat_nan_df["task_id"] == val_tid, "q__q_arch__yes"] = np.nan
    feat_nan_pq = tmp_path / "feat_nan.parquet"
    feat_nan_df.to_parquet(feat_nan_pq, index=False)
    with pytest.raises(ValueError, match="Missing or non-numeric"):
        evaluate_evolution_gate(cand_good, stable, res_pq, feat_nan_pq, mf)

    # Finding 1b: Out-of-range or inf probability must raise ValueError
    for bad_val in (-0.1, 1.25, float("inf")):
        feat_bad_df = pd.read_parquet(feat_pq)
        feat_bad_df.loc[feat_bad_df["task_id"] == val_tid, "q__q_arch__yes"] = bad_val
        feat_bad_pq = tmp_path / f"feat_bad_{abs(bad_val)}.parquet"
        feat_bad_df.to_parquet(feat_bad_pq, index=False)
        with pytest.raises(ValueError, match="Out-of-range or non-finite"):
            evaluate_evolution_gate(cand_good, stable, res_pq, feat_bad_pq, mf)

    # Finding 1c: local_regression_features_pq missing candidate question column -> NaN after concat -> ValueError
    revised_qs = [
        QuestionSpec(id="q_arch", prompt="Does this task require multi-module architectural changes?", options=["yes", "no", "unclear"]),
        QuestionSpec(id="q_conc", prompt="Does this task alter concurrency or state locks?", options=["yes", "no", "unclear"]),
    ]
    feat_rev_df = pd.read_parquet(feat_pq)
    feat_rev_df["q__q_conc__yes"] = 0.15
    feat_rev_df["q__q_conc__no"] = 0.80
    feat_rev_df["q__q_conc__unclear"] = 0.05
    feat_rev_pq = tmp_path / "feat_rev.parquet"
    feat_rev_df.to_parquet(feat_rev_pq, index=False)
    cand_revised = tmp_path / "bundles" / "v3_revised_missing_local_col"
    _write_policy_bundle(cand_revised, policy_version="v3_revised_missing_local_col", questions=revised_qs, mode="adaptive_good")

    local_ok_pq = tmp_path / "local_ok.parquet"
    local_missing_feat_pq = tmp_path / "local_missing_feat.parquet"
    pd.DataFrame(
        [
            {
                "task_id": "local-real-901",
                "source_benchmark": "local-telemetry",
                "group_key": "local:grp-1",
                "task_text": "Fix formatting",
                "canonical_model_id": "deepseek-flash",
                "thinking": None,
                "harness": "dsh",
                "n_trials": 1,
                "pass_rate": 1.0,
                "failure_type": "value_correct",
                "input_tokens": None,
                "output_tokens": None,
                "cached_tokens": None,
                "cost_usd": 0.10,
                "cost_source": "reported",
                "cost_is_lower_bound": False,
                "latency_sec": 5.0,
                "is_proxy_mapping": False,
                "proxy_penalty_usd": 0.0,
                "split": "auto_gate_val",
            }
        ]
    ).to_parquet(local_ok_pq, index=False)
    pd.DataFrame(
        [
            {
                "task_id": "local-real-901",
                "q__q_arch__yes": 0.05,
                "q__q_arch__no": 0.90,
                "q__q_arch__unclear": 0.05,
                "q__q_style__yes": 0.10,
                "q__q_style__no": 0.85,
                "q__q_style__unclear": 0.05,
                # Missing q__q_conc__* columns -> NaN after pd.concat
            }
        ]
    ).to_parquet(local_missing_feat_pq, index=False)
    with pytest.raises(ValueError, match="Missing or non-numeric"):
        evaluate_evolution_gate(
            cand_revised,
            stable,
            res_pq,
            feat_rev_pq,
            mf,
            local_regression_pq=local_ok_pq,
            local_regression_features_pq=local_missing_feat_pq,
        )

    # Finding 2: Unregistered task_id in local_regression_pq declaring forbidden split column must raise leakage ValueError
    for forbidden_split in ("frozen_milestone_holdout", "cv_train", "discovery"):
        leaked_local_df = pd.read_parquet(local_ok_pq)
        leaked_local_df["task_id"] = f"unregistered-{forbidden_split}-1"
        leaked_local_df["split"] = forbidden_split
        leaked_local_pq = tmp_path / f"local_leak_{forbidden_split}.parquet"
        leaked_local_df.to_parquet(leaked_local_pq, index=False)
        with pytest.raises(ValueError, match=f"leakage:.*{forbidden_split}"):
            evaluate_evolution_gate(
                cand_good,
                stable,
                res_pq,
                feat_pq,
                mf,
                local_regression_pq=leaked_local_pq,
            )


@pytest.mark.asyncio
async def test_ensure_candidate_question_features_incremental_and_zero_holdout_leakage(tmp_path: Path):
    res_pq, _raw_feat_pq, mf_path, initial_qs, _pricing_path = _build_dataset_fixtures(tmp_path, n_tasks=40)
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    holdout_ids = set(mf["splits"]["frozen_milestone_holdout"])
    discovery_ids = set(mf["splits"]["discovery"])
    train_val_ids = set(mf["splits"]["cv_train"]) | set(mf["splits"]["auto_gate_val"])
    assert holdout_ids

    res_df = pd.read_parquet(res_pq)
    forbidden_texts = set(
        res_df[res_df["task_id"].isin(holdout_ids | discovery_ids)]["task_text"].astype(str)
    )

    class _SpyJevClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, list[str]]] = []

        async def classify_once(
            self, packet_text: str, questions: list[QuestionSpec], *, allow_candidate_batch: bool = False
        ) -> DecisionResult:
            self.calls.append((packet_text, [q.id for q in questions]))
            return DecisionResult(
                probabilities={q.id: {"yes": 0.60, "no": 0.35, "unclear": 0.05} for q in questions},
                latency_ms=1.0,
                classifier_cost_usd=0.0002,
                raw_question_count=len(questions),
            )

    # Seed features_pq with initial_qs across train+val first via batch_classify_tasks
    features_pq = tmp_path / "features_evo.parquet"
    seed_client = _SpyJevClient()
    await ensure_candidate_question_features(initial_qs, res_pq, mf_path, features_pq, seed_client)
    assert len(seed_client.calls) == len(train_val_ids)
    for text, qids in seed_client.calls:
        assert text not in forbidden_texts
        assert qids == ["q_arch", "q_style"]

    # Now keep q_arch unchanged, rewrite q_style prompt, and add brand-new q_new
    rewritten_q_style = QuestionSpec(
        id="q_style",
        prompt="Does the task enforce strict JSON or schema output format?",
        options=["yes", "no", "unclear"],
    )
    new_q = QuestionSpec(
        id="q_new",
        prompt="Does the task modify concurrency or locking primitives?",
        options=["yes", "no", "unclear"],
    )
    inc_client = _SpyJevClient()
    out_path = await ensure_candidate_question_features(
        [initial_qs[0], rewritten_q_style, new_q],
        res_pq,
        mf_path,
        features_pq,
        inc_client,
    )
    assert out_path == features_pq
    assert len(inc_client.calls) == len(train_val_ids)
    for text, qids in inc_client.calls:
        assert text not in forbidden_texts
        assert "q_arch" not in qids
        assert set(qids) == {"q_style", "q_new"}

    merged_df = pd.read_parquet(features_pq)
    assert set(merged_df["task_id"].astype(str)) == train_val_ids
    assert set(merged_df["task_id"].astype(str)).isdisjoint(holdout_ids)

    # Even if features_pq previously had frozen_milestone_holdout rows from P2, holdout stays untouched/NaN
    holdout_sample_tid = sorted(holdout_ids)[0]
    padded_df = pd.concat(
        [
            merged_df,
            pd.DataFrame([{"task_id": holdout_sample_tid, "q__q_arch__yes": 0.5, "q__q_arch__no": 0.4, "q__q_arch__unclear": 0.1}]),
        ],
        ignore_index=True,
    )
    padded_pq = tmp_path / "features_with_holdout.parquet"
    padded_df.to_parquet(padded_pq, index=False)

    inc_client2 = _SpyJevClient()
    q_extra = QuestionSpec(
        id="q_extra",
        prompt="Does this require reading multiple directories?",
        options=["yes", "no", "unclear"],
    )
    await ensure_candidate_question_features(
        [initial_qs[0], rewritten_q_style, new_q, q_extra],
        res_pq,
        mf_path,
        padded_pq,
        inc_client2,
    )
    for text, qids in inc_client2.calls:
        assert text not in forbidden_texts
        assert qids == ["q_extra"]
    after_df = pd.read_parquet(padded_pq).set_index("task_id")
    assert pd.isna(after_df.at[holdout_sample_tid, "q__q_extra__yes"])

    # Invalid candidate question sets (>9) must fail before any Clef calls
    bad_10 = [
        QuestionSpec(id=f"qb_{i}", prompt=f"Bad q {i}?", options=["yes", "no", "unclear"])
        for i in range(10)
    ]
    bad_client = _SpyJevClient()
    with pytest.raises(ValueError, match="1\\.\\.9|<= 9|at most 9"):
        await ensure_candidate_question_features(bad_10, res_pq, mf_path, features_pq, bad_client)
    assert bad_client.calls == []


def test_promote_if_passed_handles_approval_rejection_mismatch_and_blocked_versions(tmp_path: Path):
    store = SQLiteStore(tmp_path / "rollout.sqlite")
    store.set_active_state(
        ActiveRolloutState(
            rollout_id="rollout-v1",
            stable_version="v1",
            canary_version=None,
            canary_ratio=0.0,
            stage="stable",
            stage_started_at=0.0,
            updated_at=0.0,
        )
    )
    ctrl = RolloutController(store)

    rejected_gate = EvolutionGateDecision(
        approved=False,
        reason="accuracy_regression",
        eval_split="auto_gate_val",
        candidate_sha256="sha-bad",
        stable_sha256="sha-v1",
        candidate_pass_rate=0.60,
        stable_pass_rate=0.90,
        accuracy_delta_pp=-30.0,
        candidate_cost_per_success=1.0,
        stable_cost_per_success=5.0,
        utility_gain=-0.20,
        candidate_question_count=6,
    )
    assert promote_if_passed(rejected_gate, ctrl, "v2_bad", "sha-bad") is False
    assert store.get_active_state().canary_version is None

    approved_gate = EvolutionGateDecision(
        approved=True,
        reason="passed_auto_gate_val",
        eval_split="auto_gate_val",
        candidate_sha256="sha-v2-good",
        stable_sha256="sha-v1",
        candidate_pass_rate=0.92,
        stable_pass_rate=0.90,
        accuracy_delta_pp=2.0,
        candidate_cost_per_success=3.0,
        stable_cost_per_success=6.0,
        utility_gain=0.27,
        candidate_question_count=6,
    )
    with pytest.raises(ValueError, match="mismatch|sha256"):
        promote_if_passed(approved_gate, ctrl, "v2_good", "wrong-sha")

    assert promote_if_passed(approved_gate, ctrl, "v2_good", "sha-v2-good") is True
    active = store.get_active_state()
    assert active is not None
    assert active.canary_version == "v2_good"
    assert active.stage == "canary_20"
    assert active.canary_ratio == 0.20

    # Simulate rollback + blacklisting of v2_bad / sha-v2-bad
    store.block_version("v2_blocked", "sha-v2-blocked", reason="cache_collapse")
    blocked_gate = approved_gate.model_copy(update={"candidate_sha256": "sha-v2-blocked"})
    with pytest.raises(ValueError, match="blocked"):
        promote_if_passed(blocked_gate, ctrl, "v2_blocked", "sha-v2-blocked")
    with pytest.raises(ValueError, match="blocked"):
        promote_if_passed(blocked_gate, ctrl, "v3_repackaged", "sha-v2-blocked")
    store.close()


def test_p5_neon_evolution_prompt_template_exists_and_enforces_boundaries():
    prompt_path = Path("offline/evolution/prompts/p5_neon_evolution.md")
    assert prompt_path.is_file()
    text = prompt_path.read_text(encoding="utf-8")
    assert "frozen_milestone_holdout" in text
    assert "auto_gate_val" in text
    assert "unclear" in text
    assert "9" in text
    assert "cache_hit_ratio" in text or "cache_break_count" in text
    assert "out_features_pq" in text


def test_validate_evolution_questions_case_insensitive_dedup_and_promote_leakage(tmp_path: Path):
    with pytest.raises(ValueError, match="Duplicate candidate question id"):
        validate_evolution_questions(
            [
                {"id": "q_arch", "prompt": "First question?", "options": ["yes", "no", "unclear"]},
                {"id": "Q_Arch", "prompt": "Second question?", "options": ["yes", "no", "unclear"]},
            ]
        )

    with pytest.raises(ValueError, match="Duplicate candidate question prompt"):
        validate_evolution_questions(
            [
                {"id": "q_one", "prompt": "Needs   multi-step\twork?", "options": ["yes", "no", "unclear"]},
                {"id": "q_two", "prompt": "needs multi-step work?", "options": ["yes", "no", "unclear"]},
            ]
        )

    store = SQLiteStore(tmp_path / "promote_leak.sqlite")
    try:
        store.set_active_state(
            ActiveRolloutState(
                rollout_id="r1",
                stable_version="v1",
                canary_version=None,
                canary_ratio=0.0,
                stage="stable",
                stage_started_at=0.0,
                updated_at=0.0,
            )
        )
        ctrl = RolloutController(store)
        holdout_gate = EvolutionGateDecision(
            approved=True,
            reason="tampered",
            eval_split="frozen_milestone_holdout",
            candidate_sha256="sha-cand",
            stable_sha256="sha-v1",
            candidate_pass_rate=0.9,
            stable_pass_rate=0.8,
            accuracy_delta_pp=10.0,
            candidate_cost_per_success=1.0,
            stable_cost_per_success=5.0,
            utility_gain=0.5,
            candidate_question_count=2,
        )
        with pytest.raises(ValueError, match="leakage"):
            promote_if_passed(holdout_gate, ctrl, "v2", "sha-cand")
    finally:
        store.close()


def test_mine_misroute_packet_cost_fallback_max_samples_and_rejects_nan(tmp_path: Path):
    db_path = tmp_path / "miner_edge.sqlite"
    store = SQLiteStore(db_path)
    try:
        for i in range(4):
            store.insert_routing_decision(
                trace_id=f"tr-m-{i}",
                session_id=f"sess-m-{i}",
                rollout_id="r1",
                policy_version="v1",
                bucket="stable",
                selected_model="deepseek-flash",
                thinking=None,
                decision_reason="min_expected_loss",
                clef_called=True,
                clef_probs={"q1": {"yes": 0.2, "no": 0.7, "unclear": 0.1}},
                classifier_cost_usd=0.00035,
                created_at=10.0 + i,
            )
            store.insert_telemetry_event(
                trace_id=f"tr-m-{i}",
                session_id=f"sess-m-{i}",
                policy_version="v1",
                bucket="stable",
                route_source="sidecar_routed",
                selected_model="deepseek-flash",
                misroute_suspected=True,
                execution_cost_usd=0.05,
                classifier_cost_usd=0.0,
                created_at=10.0 + i,
            )
    finally:
        store.close()

    all_res = mine_misroute_packet(db_path, min_new_events=1, max_samples=None)
    assert all_res.misroute_count == 4
    assert len(all_res.samples) == 4
    assert all(s.classifier_cost_usd == pytest.approx(0.00035) for s in all_res.samples)

    zero_res = mine_misroute_packet(db_path, min_new_events=1, max_samples=0)
    assert zero_res.misroute_count == 4
    assert zero_res.samples == []

    with pytest.raises(ValueError, match="NaN|Out of range"):
        _write_json_atomic({"bad": float("nan")}, tmp_path / "nan.json")


@pytest.mark.asyncio
async def test_ensure_features_protects_shared_holdout_and_isolates_rewritten_candidate_features(
    tmp_path: Path,
):
    res_pq, _raw_feat_pq, mf_path, initial_qs, pricing_path = _build_dataset_fixtures(
        tmp_path, n_tasks=40
    )
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    holdout_ids = set(mf["splits"]["frozen_milestone_holdout"])
    train_val_ids = set(mf["splits"]["cv_train"]) | set(mf["splits"]["auto_gate_val"])
    res_df = pd.read_parquet(res_pq)
    hard_tids = set(
        res_df[res_df["task_text"].astype(str).str.contains("Hard architectural")]["task_id"].astype(str)
    )

    class _RealisticJevClient:
        def __init__(self, *, flip_q_style_for_easy: bool = False) -> None:
            self.calls: list[tuple[str, list[str]]] = []
            self.flip = flip_q_style_for_easy

        async def classify_once(
            self, packet_text: str, questions: list[QuestionSpec], *, allow_candidate_batch: bool = False
        ) -> DecisionResult:
            self.calls.append((packet_text, [q.id for q in questions]))
            is_hard = "Hard architectural" in packet_text
            probs: dict[str, dict[str, float]] = {}
            for q in questions:
                if q.id == "q_arch":
                    probs[q.id] = (
                        {"yes": 0.90, "no": 0.07, "unclear": 0.03}
                        if is_hard
                        else {"yes": 0.08, "no": 0.89, "unclear": 0.03}
                    )
                elif q.id == "q_style" and self.flip:
                    probs[q.id] = (
                        {"yes": 0.10, "no": 0.85, "unclear": 0.05}
                        if is_hard
                        else {"yes": 0.85, "no": 0.10, "unclear": 0.05}
                    )
                else:
                    probs[q.id] = {"yes": 0.20, "no": 0.75, "unclear": 0.05}
            return DecisionResult(
                probabilities=probs,
                latency_ms=1.0,
                classifier_cost_usd=0.0002,
                raw_question_count=len(questions),
            )

    # Seed shared_pq across ALL splits (including frozen_milestone_holdout) with v1 initial_qs
    shared_pq = tmp_path / "shared_clef_features.parquet"
    await batch_classify_tasks(
        res_pq, initial_qs, _RealisticJevClient(), shared_pq, merge_existing=False
    )
    shared_bytes_before = shared_pq.read_bytes()
    shared_before_df = pd.read_parquet(shared_pq).set_index("task_id")
    assert holdout_ids.issubset(set(shared_before_df.index))

    rewritten_q_style = QuestionSpec(
        id="q_style",
        prompt="Does this task enforce strict JSON output schema?",
        options=["yes", "no", "unclear"],
    )
    cand_questions = [initial_qs[0], rewritten_q_style]

    # 1. Rewriting an existing qid in-place on shared_pq containing holdout rows MUST raise ValueError
    in_place_client = _RealisticJevClient(flip_q_style_for_easy=True)
    with pytest.raises(ValueError, match="out_features_pq|in-place|frozen_milestone_holdout"):
        await ensure_candidate_question_features(
            cand_questions, res_pq, mf_path, shared_pq, in_place_client
        )
    assert in_place_client.calls == []
    assert shared_pq.read_bytes() == shared_bytes_before

    # 2. Isolated out_features_pq leaves shared_pq byte-for-byte untouched & contains only train+val
    cand_pq = tmp_path / "cand_clef_features.parquet"
    iso_client = _RealisticJevClient(flip_q_style_for_easy=True)
    out_p = await ensure_candidate_question_features(
        cand_questions,
        res_pq,
        mf_path,
        shared_pq,
        iso_client,
        out_features_pq=cand_pq,
    )
    assert out_p == cand_pq
    assert shared_pq.read_bytes() == shared_bytes_before
    # Only rewritten q_style should be re-classified (q_arch reused without extra Clef calls)
    assert len(iso_client.calls) == len(train_val_ids)
    assert all(qids == ["q_style"] for _, qids in iso_client.calls)

    cand_df = pd.read_parquet(cand_pq).set_index("task_id")
    assert set(cand_df.index) == train_val_ids
    assert set(cand_df.index).isdisjoint(holdout_ids)
    # Check easy vs hard task probs updated cleanly in cand_pq
    some_easy = next(tid for tid in train_val_ids if tid not in hard_tids)
    assert cand_df.at[some_easy, "q__q_style__yes"] == pytest.approx(0.85)
    assert shared_before_df.at[some_easy, "q__q_style__yes"] == pytest.approx(0.20)

    # 3. evaluate_evolution_gate uses shared_pq for stable_bundle and cand_pq for candidate_bundle
    stable_dir = tmp_path / "bundles" / "v1_stable"
    cand_dir = tmp_path / "bundles" / "v2_cand"
    _write_policy_bundle(stable_dir, policy_version="v1_stable", questions=initial_qs, mode="always_strong")
    _write_policy_bundle(cand_dir, policy_version="v2_cand", questions=cand_questions, mode="adaptive_good")

    dec = evaluate_evolution_gate(
        cand_dir,
        stable_dir,
        res_pq,
        shared_pq,
        mf_path,
        pricing_path=pricing_path,
        candidate_features_pq=cand_pq,
    )
    assert dec.approved is True

    # 4. Passing shared_pq for candidate_bundle (or cand_pq for stable_bundle) MUST reject hash mismatch!
    with pytest.raises(ValueError, match="question hash mismatch"):
        evaluate_evolution_gate(
            cand_dir,
            stable_dir,
            res_pq,
            shared_pq,
            mf_path,
            pricing_path=pricing_path,
        )
    with pytest.raises(ValueError, match="question hash mismatch"):
        evaluate_evolution_gate(
            cand_dir,
            stable_dir,
            res_pq,
            cand_pq,
            mf_path,
            pricing_path=pricing_path,
            candidate_features_pq=cand_pq,
        )
