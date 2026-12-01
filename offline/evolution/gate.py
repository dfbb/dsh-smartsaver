"""P5 incremental candidate feature extraction, auto_gate_val gate, and canary promotion."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from control_plane.config_loader.loader import ActionKey, ExecutionAction
from control_plane.jev_client.client import JevDecisionClient, QuestionSpec
from control_plane.jev_client.questions import load_frozen_questions
from control_plane.policy_engine.cache_cost import CacheState
from control_plane.policy_engine.engine import (
    PolicyEngine,
    decode_action_key,
    encode_action_key,
)
from control_plane.rollout.controller import RolloutController
from offline.ingest.pipeline import _load_pricing_table, assert_no_split_leakage
from offline.policy.baselines import _action_to_execution_action
from offline.policy.trainer import _load_canonical_results, impute_missing_costs
from offline.selection.selector import (
    _HASH_META_KEY,
    _question_spec_signature,
    _read_existing_features_and_hashes,
    _write_features_parquet,
    batch_classify_tasks,
    feature_col_name,
)

_ALLOWED_EVOLUTION_FEATURE_SPLITS: set[str] = {"cv_train", "auto_gate_val"}
_MAX_EVOLUTION_QUESTIONS = 9


class EvolutionGateDecision(BaseModel):
    """Validation decision comparing a candidate bundle against stable on auto_gate_val."""

    model_config = ConfigDict(frozen=True)

    approved: bool
    reason: str
    eval_split: str
    candidate_sha256: str
    stable_sha256: str
    candidate_pass_rate: float
    stable_pass_rate: float
    accuracy_delta_pp: float
    candidate_cost_per_success: float
    stable_cost_per_success: float
    utility_gain: float
    candidate_question_count: int
    n_eval_tasks: int = 0
    candidate_mean_cost_usd: float = 0.0
    stable_mean_cost_usd: float = 0.0
    candidate_classifier_cost_usd: float = 0.0
    stable_classifier_cost_usd: float = 0.0


def validate_evolution_questions(
    questions: Sequence[QuestionSpec | Mapping[str, Any]],
) -> list[QuestionSpec]:
    """Validate 1..9 candidate questions, requiring unique IDs, unique prompts, and 'unclear'."""
    if not (1 <= len(questions) <= _MAX_EVOLUTION_QUESTIONS):
        raise ValueError(
            f"Candidate questions count {len(questions)} must be in 1..{_MAX_EVOLUTION_QUESTIONS}"
        )

    validated: list[QuestionSpec] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for raw_q in questions:
        spec = QuestionSpec.model_validate(raw_q)
        norm_id = spec.id.lower()
        if spec.id in seen_ids or norm_id in seen_ids:
            raise ValueError(f"Duplicate candidate question id: {spec.id!r}")
        seen_ids.add(spec.id)
        seen_ids.add(norm_id)

        norm_prompt = " ".join(spec.prompt.lower().split())
        if norm_prompt in seen_prompts:
            raise ValueError(f"Duplicate candidate question prompt for {spec.id!r}")
        seen_prompts.add(norm_prompt)
        validated.append(spec)
    return validated


def _extract_existing_options_by_qid(df: pd.DataFrame) -> dict[str, set[str]]:
    opts_by_qid: dict[str, set[str]] = {}
    for col in df.columns:
        if col.startswith("q__") and "__" in col[3:]:
            _, qid_part, opt_part = col.split("__", 2)
            opts_by_qid.setdefault(qid_part, set()).add(opt_part)
    return opts_by_qid


def _detect_rewritten_question_ids(
    questions: Sequence[QuestionSpec],
    existing_df: pd.DataFrame,
    prev_hashes: Mapping[str, str],
) -> list[str]:
    existing_opts = _extract_existing_options_by_qid(existing_df)
    rewritten: list[str] = []
    for q in questions:
        cur_sig = _question_spec_signature(q)
        prev_sig = prev_hashes.get(q.id)
        if prev_sig is not None and prev_sig != cur_sig:
            rewritten.append(q.id)
        elif q.id in existing_opts and existing_opts[q.id] != set(q.options):
            rewritten.append(q.id)
    return rewritten


def _verify_parquet_question_hashes(
    pq_path: Path,
    questions: Sequence[QuestionSpec],
    *,
    label: str,
) -> None:
    schema = pq.read_schema(pq_path)
    if not schema.metadata or _HASH_META_KEY not in schema.metadata:
        return
    raw_meta = json.loads(schema.metadata[_HASH_META_KEY].decode("utf-8"))
    if not isinstance(raw_meta, Mapping):
        raise ValueError(f"Malformed dsh_question_hashes metadata in {pq_path}")
    recorded = {str(k): str(v) for k, v in raw_meta.items()}
    for q in questions:
        expected_sig = _question_spec_signature(q)
        recorded_sig = recorded.get(q.id)
        if recorded_sig != expected_sig:
            raise ValueError(
                f"question hash mismatch for {label} question {q.id!r} in {pq_path}: "
                f"expected {expected_sig}, found {recorded_sig!r}"
            )


async def ensure_candidate_question_features(
    candidate_questions: list[QuestionSpec],
    results_pq: Path,
    manifest_path: Path,
    features_pq: Path,
    jev_client: JevDecisionClient,
    *,
    out_features_pq: Path | None = None,
    clef_chunk_size: int = 9,
    concurrency: int = 4,
    max_attempts: int = 3,
    max_failure_rate: float = 0.005,
    checkpoint_every: int = 25,
    retry_base_delay_sec: float = 0.25,
) -> Path:
    """Incrementally classify missing/rewritten candidate questions strictly on cv_train + auto_gate_val."""
    validated_questions = validate_evolution_questions(candidate_questions)

    mf_path = Path(manifest_path)
    if not mf_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {mf_path}")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    splits_raw = manifest.get("splits")
    if not isinstance(splits_raw, Mapping):
        raise ValueError(f"Manifest missing valid 'splits' mapping: {mf_path}")

    allowed_ids = sorted(
        {
            str(tid)
            for split_name in _ALLOWED_EVOLUTION_FEATURE_SPLITS
            for tid in splits_raw.get(split_name, [])
        }
    )
    if not allowed_ids:
        raise ValueError("Manifest contains zero cv_train / auto_gate_val tasks")
    assert_no_split_leakage(
        allowed_ids, mf_path, allowed_splits=set(_ALLOWED_EVOLUTION_FEATURE_SPLITS)
    )

    res_path = Path(results_pq)
    if not res_path.is_file():
        raise FileNotFoundError(f"Results parquet not found: {res_path}")
    res_df = pd.read_parquet(res_path)
    if "task_id" not in res_df.columns or "task_text" not in res_df.columns:
        raise ValueError(f"Results parquet {res_path} missing 'task_id' or 'task_text'")

    allowed_set = set(allowed_ids)
    filtered_df = res_df[res_df["task_id"].astype(str).isin(allowed_set)].copy()
    if filtered_df.empty:
        raise ValueError("No cv_train or auto_gate_val rows found in results_pq")

    selected_task_ids = sorted(filtered_df["task_id"].astype(str).unique().tolist())
    assert_no_split_leakage(
        selected_task_ids, mf_path, allowed_splits=set(_ALLOWED_EVOLUTION_FEATURE_SPLITS)
    )

    src_features = Path(features_pq)
    out_features = Path(out_features_pq) if out_features_pq is not None else src_features
    same_target = out_features.resolve() == src_features.resolve()

    if src_features.is_file():
        src_df, src_hashes = _read_existing_features_and_hashes(src_features)
        src_non_allowed = {
            str(tid).strip() for tid in src_df["task_id"].tolist()
        } - allowed_set
        src_rewritten = _detect_rewritten_question_ids(
            validated_questions, src_df, src_hashes
        )
        if same_target and src_non_allowed and src_rewritten:
            raise ValueError(
                f"Refusing to overwrite shared features parquet {src_features} in-place for rewritten "
                f"question id(s) {src_rewritten} because it contains {len(src_non_allowed)} "
                "non-(cv_train, auto_gate_val) task rows (e.g., frozen_milestone_holdout or discovery); "
                "pass an isolated out_features_pq or use a new versioned question id such as '<qid>_v2'."
            )
        if not same_target and not out_features.is_file():
            seeded_df = src_df[src_df["task_id"].astype(str).isin(allowed_set)].copy()
            if not seeded_df.empty:
                _write_features_parquet(seeded_df, src_hashes, out_features)

    if not same_target and out_features.is_file():
        tgt_df, tgt_hashes = _read_existing_features_and_hashes(out_features)
        tgt_non_allowed = {
            str(tid).strip() for tid in tgt_df["task_id"].tolist()
        } - allowed_set
        tgt_rewritten = _detect_rewritten_question_ids(
            validated_questions, tgt_df, tgt_hashes
        )
        if tgt_non_allowed and tgt_rewritten:
            raise ValueError(
                f"Refusing to overwrite {out_features} in-place for rewritten question id(s) "
                f"{tgt_rewritten} because it contains {len(tgt_non_allowed)} non-(cv_train, auto_gate_val) rows"
            )

    with tempfile.TemporaryDirectory(prefix="smartsaver_evo_feat_") as tmp_dir:
        filtered_pq = Path(tmp_dir) / "filtered_train_val.parquet"
        filtered_df.to_parquet(filtered_pq, index=False)
        return await batch_classify_tasks(
            parquet_path=filtered_pq,
            questions=validated_questions,
            client=jev_client,
            out_features=out_features,
            merge_existing=True,
            clef_chunk_size=clef_chunk_size,
            concurrency=concurrency,
            max_attempts=max_attempts,
            max_failure_rate=max_failure_rate,
            checkpoint_every=checkpoint_every,
            retry_base_delay_sec=retry_base_delay_sec,
        )


def _extract_probs_for_bundle(
    feat_df: pd.DataFrame,
    task_ids: Sequence[str],
    questions: Sequence[QuestionSpec],
) -> dict[str, dict[str, dict[str, float]]]:
    if "task_id" not in feat_df.columns:
        raise ValueError("Features parquet missing required 'task_id' column")

    required_cols = [
        feature_col_name(q.id, opt) for q in questions for opt in q.options
    ]
    missing_cols = [col for col in required_cols if col not in feat_df.columns]
    if missing_cols:
        raise ValueError(
            f"Features parquet missing columns for bundle questions: {missing_cols}"
        )

    deduped = feat_df.drop_duplicates(subset=["task_id"], keep="last").set_index("task_id")
    missing_tasks = [tid for tid in task_ids if tid not in deduped.index]
    if missing_tasks:
        raise ValueError(
            f"Features parquet missing {len(missing_tasks)} evaluation tasks (first={missing_tasks[0]!r})"
        )

    probs_by_task: dict[str, dict[str, dict[str, float]]] = {}
    for tid in task_ids:
        row = deduped.loc[tid]
        task_probs: dict[str, dict[str, float]] = {}
        for q in questions:
            q_probs: dict[str, float] = {}
            for opt in q.options:
                col = feature_col_name(q.id, opt)
                raw_val = row[col]
                if raw_val is None or pd.isna(raw_val) or isinstance(raw_val, bool):
                    raise ValueError(
                        f"Missing or non-numeric feature probability for task {tid!r}, column {col!r}: {raw_val!r}"
                    )
                val = float(raw_val)
                if not math.isfinite(val) or val < 0.0 or val > 1.0:
                    raise ValueError(
                        f"Out-of-range or non-finite feature probability for task {tid!r}, column {col!r}: {val!r}"
                    )
                q_probs[opt] = val
            task_probs[q.id] = q_probs
        probs_by_task[tid] = task_probs
    return probs_by_task


def _resolve_bundle_actions(
    policy_raw: Mapping[str, Any],
    piv_pass: pd.DataFrame,
) -> tuple[list[ExecutionAction], ExecutionAction, str]:
    active_keys: list[ActionKey] = [
        decode_action_key(a) for a in policy_raw.get("active_actions", [])
    ]
    if not active_keys:
        raise ValueError("Bundle routing_policy.json has empty 'active_actions'")

    raw_strong = policy_raw.get("strong_anchor_action")
    if isinstance(raw_strong, str) and raw_strong.strip():
        strong_key = decode_action_key(raw_strong.strip())
    else:
        default_strong = ("claude-opus-5-5", "max")
        if default_strong in active_keys or encode_action_key(default_strong) in piv_pass.columns:
            strong_key = default_strong
        else:
            strong_key = active_keys[0]

    strong_str = encode_action_key(strong_key)
    if strong_key not in active_keys:
        active_keys.append(strong_key)
    candidate_actions = [_action_to_execution_action(k) for k in active_keys]
    strong_exec = _action_to_execution_action(strong_key)
    return candidate_actions, strong_exec, strong_str


def _evaluate_bundle_deterministically(
    *,
    engine: PolicyEngine,
    policy_raw: Mapping[str, Any],
    task_ids: Sequence[str],
    task_groups: Mapping[str, str],
    probs_by_task: Mapping[str, dict[str, dict[str, float]]],
    piv_pass: pd.DataFrame,
    piv_cost: pd.DataFrame,
) -> tuple[float, float, float]:
    candidate_actions, strong_exec, strong_str = _resolve_bundle_actions(
        policy_raw, piv_pass
    )
    models_present = sorted(c for c in piv_pass.columns if piv_pass[c].notna().any())
    cold_state = CacheState(
        prefix_tokens=0,
        expected_new_tokens=0,
        seconds_since_last_turn=float("inf"),
    )

    passes = np.empty(len(task_ids), dtype=np.float64)
    total_costs = np.empty(len(task_ids), dtype=np.float64)

    for idx, tid in enumerate(task_ids):
        decision = engine.choose(
            probs_by_task[tid],
            candidate_actions,
            cold_state,
            strong_anchor=strong_exec,
            task_cost_overrides=engine.expected_task_costs or None,
            rework_cost_override=engine.offline_rework_cost_usd,
            query_group=task_groups.get(tid),
        )
        chain = [
            encode_action_key((decision.selected_model, decision.thinking)),
            *[
                encode_action_key((item["model_id"], item["thinking"]))  # type: ignore[arg-type]
                for item in decision.fallback_chain
            ],
            strong_str,
            *models_present,
        ]
        row_p = piv_pass.loc[tid]
        chosen_act = next(
            (act for act in chain if act in row_p.index and not np.isnan(row_p[act])),
            None,
        )
        if chosen_act is None:
            raise ValueError(f"Task {tid!r} has zero observed canonical models")

        passes[idx] = float(piv_pass.at[tid, chosen_act])
        total_costs[idx] = float(piv_cost.at[tid, chosen_act]) + float(
            engine.classifier_cost_usd
        )

    pass_rate = float(np.mean(passes)) if len(passes) > 0 else 0.0
    mean_cost = float(np.mean(total_costs)) if len(total_costs) > 0 else 0.0
    tot_succ = float(np.sum(passes))
    cps = float(np.sum(total_costs)) / tot_succ if tot_succ > 0.0 else float("inf")
    return pass_rate, mean_cost, cps


def evaluate_evolution_gate(
    candidate_bundle: Path,
    stable_bundle: Path,
    results_pq: Path,
    features_pq: Path,
    manifest_path: Path,
    eval_split: str = "auto_gate_val",
    min_utility_gain: float = 0.01,
    *,
    pricing_path: Path | None = None,
    candidate_features_pq: Path | None = None,
    local_regression_pq: Path | None = None,
    local_regression_features_pq: Path | None = None,
    max_accuracy_drop_pp: float = 0.0,
) -> EvolutionGateDecision:
    """Gate a candidate policy strictly on ``auto_gate_val`` (+ optional local regression set)."""
    if eval_split != "auto_gate_val":
        raise ValueError(
            f"leakage: evolution gate only allows eval_split='auto_gate_val', got {eval_split!r}"
        )
    if max_accuracy_drop_pp < 0.0:
        raise ValueError(f"max_accuracy_drop_pp must be >= 0, got {max_accuracy_drop_pp}")

    mf_path = Path(manifest_path)
    if not mf_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {mf_path}")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    val_task_ids = sorted(str(t) for t in manifest.get("splits", {}).get("auto_gate_val", []))
    if not val_task_ids:
        raise ValueError(f"Manifest {mf_path} contains zero 'auto_gate_val' tasks")
    assert_no_split_leakage(val_task_ids, mf_path, allowed_splits={"auto_gate_val"})

    cand_dir = Path(candidate_bundle)
    stable_dir = Path(stable_bundle)
    cand_questions, _ = load_frozen_questions(cand_dir / "questions.json")
    validate_evolution_questions(cand_questions)

    pricing_override = _load_pricing_table(pricing_path) if pricing_path is not None else None
    cand_engine = PolicyEngine.from_bundle(cand_dir, pricing=pricing_override)
    stable_engine = PolicyEngine.from_bundle(stable_dir, pricing=pricing_override)
    cand_policy_raw = json.loads((cand_dir / "routing_policy.json").read_text(encoding="utf-8"))
    stable_policy_raw = json.loads((stable_dir / "routing_policy.json").read_text(encoding="utf-8"))

    all_mapped = _load_canonical_results(results_pq)
    val_df = all_mapped[all_mapped["task_id"].astype(str).isin(set(val_task_ids))].copy()
    if val_df.empty:
        raise ValueError("No canonical benchmark rows found for split 'auto_gate_val'")

    present_val_ids = sorted(val_df["task_id"].astype(str).unique().tolist())
    assert_no_split_leakage(present_val_ids, mf_path, allowed_splits={"auto_gate_val"})

    task_to_split: dict[str, str] = manifest.get("task_to_split") or {}
    task_to_group: dict[str, str] = manifest.get("task_to_group") or {}
    task_groups: dict[str, str] = {
        tid: str(task_to_group.get(tid, tid)) for tid in present_val_ids
    }

    eval_dfs = [val_df]
    eval_task_ids = list(present_val_ids)
    stable_feat_pq = Path(features_pq)
    cand_feat_pq = (
        Path(candidate_features_pq)
        if candidate_features_pq is not None
        else stable_feat_pq
    )
    _verify_parquet_question_hashes(stable_feat_pq, stable_engine.questions, label="stable")
    _verify_parquet_question_hashes(cand_feat_pq, cand_engine.questions, label="candidate")
    stable_feat_df = pd.read_parquet(stable_feat_pq)
    cand_feat_df = (
        stable_feat_df
        if cand_feat_pq.resolve() == stable_feat_pq.resolve()
        else pd.read_parquet(cand_feat_pq)
    )

    if local_regression_pq is not None:
        local_df = _load_canonical_results(local_regression_pq)
        if not local_df.empty:
            if "split" in local_df.columns:
                for raw_tid, raw_split in zip(
                    local_df["task_id"].astype(str).tolist(),
                    local_df["split"].tolist(),
                ):
                    if raw_split is not None and not pd.isna(raw_split):
                        split_str = str(raw_split).strip()
                        if split_str and split_str != "auto_gate_val":
                            raise ValueError(
                                f"leakage: local_regression_pq row for task {raw_tid!r} declares forbidden split {split_str!r}"
                            )
            local_tids = sorted(local_df["task_id"].astype(str).unique().tolist())
            for tid in local_tids:
                split_owner = task_to_split.get(tid)
                if split_owner is not None and split_owner != "auto_gate_val":
                    raise ValueError(
                        f"leakage: local_regression_pq includes task {tid!r} from forbidden split {split_owner!r}"
                    )
                if tid not in task_groups:
                    grp_vals = local_df[local_df["task_id"].astype(str) == tid]["group_key"].dropna()
                    task_groups[tid] = str(grp_vals.iloc[0]) if not grp_vals.empty else tid
            eval_dfs.append(local_df)
            eval_task_ids = sorted(set(eval_task_ids) | set(local_tids))
            if local_regression_features_pq is not None:
                local_feat_path = Path(local_regression_features_pq)
                _verify_parquet_question_hashes(
                    local_feat_path,
                    stable_engine.questions,
                    label="stable_local_regression",
                )
                _verify_parquet_question_hashes(
                    local_feat_path,
                    cand_engine.questions,
                    label="candidate_local_regression",
                )
                local_feat_df = pd.read_parquet(local_feat_path)
                stable_feat_df = pd.concat([stable_feat_df, local_feat_df], ignore_index=True)
                cand_feat_df = pd.concat([cand_feat_df, local_feat_df], ignore_index=True)

    eval_df = pd.concat(eval_dfs, ignore_index=True)
    effective_pricing = pricing_override or stable_engine.pricing or cand_engine.pricing
    reference_medians = (
        stable_policy_raw.get("imputed_cost_medians_usd")
        or cand_policy_raw.get("imputed_cost_medians_usd")
    )
    eval_df, _, _ = impute_missing_costs(
        eval_df,
        effective_pricing,
        reference_medians=reference_medians,
    )

    piv_pass = eval_df.pivot_table(
        index="task_id", columns="action_key_str", values="pass_rate", aggfunc="mean"
    ).reindex(eval_task_ids)
    piv_cost = eval_df.pivot_table(
        index="task_id", columns="action_key_str", values="cost_usd", aggfunc="mean"
    ).reindex(eval_task_ids)

    cand_probs = _extract_probs_for_bundle(cand_feat_df, eval_task_ids, cand_engine.questions)
    stable_probs = _extract_probs_for_bundle(stable_feat_df, eval_task_ids, stable_engine.questions)

    cand_pass, cand_mean_cost, cand_cps = _evaluate_bundle_deterministically(
        engine=cand_engine,
        policy_raw=cand_policy_raw,
        task_ids=eval_task_ids,
        task_groups=task_groups,
        probs_by_task=cand_probs,
        piv_pass=piv_pass,
        piv_cost=piv_cost,
    )
    stable_pass, stable_mean_cost, stable_cps = _evaluate_bundle_deterministically(
        engine=stable_engine,
        policy_raw=stable_policy_raw,
        task_ids=eval_task_ids,
        task_groups=task_groups,
        probs_by_task=stable_probs,
        piv_pass=piv_pass,
        piv_cost=piv_cost,
    )

    accuracy_delta = cand_pass - stable_pass
    accuracy_delta_pp = accuracy_delta * 100.0
    if math.isfinite(cand_cps) and math.isfinite(stable_cps) and stable_cps > 0.0:
        cost_reduction_ratio = (stable_cps - cand_cps) / stable_cps
    elif not math.isfinite(stable_cps) and math.isfinite(cand_cps):
        cost_reduction_ratio = 0.0
    elif not math.isfinite(cand_cps) and math.isfinite(stable_cps):
        cost_reduction_ratio = -1.0
    else:
        cost_reduction_ratio = 0.0

    # Composite utility combines pass-rate gain with 0.5x relative cost-per-success reduction.
    utility_gain = accuracy_delta + 0.5 * cost_reduction_ratio

    if accuracy_delta_pp < -float(max_accuracy_drop_pp) - 1e-9:
        approved = False
        reason = (
            f"accuracy_regression: delta={accuracy_delta_pp:+.4f}pp "
            f"< -{float(max_accuracy_drop_pp):.4f}pp"
        )
    elif utility_gain + 1e-12 < float(min_utility_gain):
        approved = False
        reason = (
            f"insufficient_utility_gain: utility_gain={utility_gain:.6f} "
            f"< min_utility_gain={float(min_utility_gain):.6f}"
        )
    else:
        approved = True
        reason = (
            f"passed_auto_gate_val: delta={accuracy_delta_pp:+.4f}pp, "
            f"utility_gain={utility_gain:+.6f}"
        )

    return EvolutionGateDecision(
        approved=approved,
        reason=reason,
        eval_split=eval_split,
        candidate_sha256=str(cand_engine.bundle_sha256 or ""),
        stable_sha256=str(stable_engine.bundle_sha256 or ""),
        candidate_pass_rate=round(cand_pass, 6),
        stable_pass_rate=round(stable_pass, 6),
        accuracy_delta_pp=round(accuracy_delta_pp, 4),
        candidate_cost_per_success=round(cand_cps, 6) if math.isfinite(cand_cps) else float("inf"),
        stable_cost_per_success=round(stable_cps, 6) if math.isfinite(stable_cps) else float("inf"),
        utility_gain=round(utility_gain, 6),
        candidate_question_count=len(cand_questions),
        n_eval_tasks=len(eval_task_ids),
        candidate_mean_cost_usd=round(cand_mean_cost, 6),
        stable_mean_cost_usd=round(stable_mean_cost, 6),
        candidate_classifier_cost_usd=round(float(cand_engine.classifier_cost_usd), 6),
        stable_classifier_cost_usd=round(float(stable_engine.classifier_cost_usd), 6),
    )


def promote_if_passed(
    gate: EvolutionGateDecision,
    controller: RolloutController,
    version: str,
    bundle_sha256: str,
    *,
    now_ts: float | None = None,
) -> bool:
    """Register candidate into ``canary_20`` only when ``gate.approved`` and SHA-256 matches."""
    if gate.eval_split != "auto_gate_val":
        raise ValueError(
            f"leakage: cannot promote evolution decision evaluated on {gate.eval_split!r}; "
            "only 'auto_gate_val' is permitted"
        )
    if not gate.approved:
        return False

    clean_version = version.strip()
    clean_sha = bundle_sha256.strip()
    if not clean_version:
        raise ValueError("Candidate version must be a non-empty string")
    if clean_sha != gate.candidate_sha256:
        raise ValueError(
            f"Candidate bundle_sha256 mismatch: expected {gate.candidate_sha256!r}, got {clean_sha!r}"
        )

    controller.register_candidate(clean_version, clean_sha, now_ts=now_ts)
    return True
