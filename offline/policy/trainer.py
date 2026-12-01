"""P3 offline 4-family policy trainer with grouped CV, NaN masking, and deterministic bundle freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from control_plane.config_loader.loader import ActionKey
from control_plane.jev_client.client import QuestionSpec
from control_plane.policy_engine.cache_cost import CacheControlConfig
from control_plane.policy_engine.engine import (
    compute_bundle_sha256,
    decode_action_key,
    encode_action_key,
    predict_policy_scores_matrix,
)
from offline.ingest.pipeline import (
    _load_model_mapping,
    _load_pricing_table,
    assert_no_split_leakage,
)
from offline.ingest.schema import normalize_thinking
from offline.selection.selector import (
    compute_questions_sha256,
    feature_col_name,
    load_frozen_questions,
)

POLICY_FAMILIES: tuple[str, ...] = (
    "sparse_tree_1_2",
    "shallow_tree_d4",
    "cross_source_knn_12",
    "l2_logreg",
)
_FAMILY_COMPLEXITY_RANK: dict[str, int] = {
    "sparse_tree_1_2": 0,
    "shallow_tree_d4": 1,
    "l2_logreg": 2,
    "cross_source_knn_12": 3,
}


class CandidateEvaluation(BaseModel):
    """Cross-validation metrics for one (family, action_subset, utility) candidate."""

    model_config = ConfigDict(frozen=True)

    family: str
    subset_name: str
    active_actions: list[str]
    hyperparams: dict[str, Any]
    rework_cost_usd: float
    cv_pass_rate: float
    cv_delta_pass_pp: float
    cv_mean_cost_usd: float
    cv_cost_per_successful_task: float
    cv_cost_reduction_pct: float
    cv_fallback_count: int
    feasible_within_safety_margin: bool
    feasible_within_3pp: bool


class TrainingReport(BaseModel):
    """Frozen P3 training output and 4-family grouped CV summary."""

    model_config = ConfigDict(frozen=True)

    winner_family: str
    winner_subset_name: str
    active_actions: list[str]
    critical_question_ids: list[str]
    family_candidates_evaluated: list[str]
    best_per_family: dict[str, CandidateEvaluation]
    strong_anchor_action: str
    strong_anchor_cv_pass_rate: float
    strong_anchor_cv_cost_per_success: float
    winner_cv_pass_rate: float
    winner_cv_cost_per_success: float
    offline_rework_cost_usd: float
    missing_costs_imputed: int
    bundle_sha256: str
    questions_sha256: str
    out_bundle_dir: Path


def _canonical_row_thinking(raw: object) -> str | None:
    if raw is None or pd.isna(raw):
        return None
    if isinstance(raw, str) and raw.strip().lower() == "nan":
        return None
    return normalize_thinking(raw)


def _load_canonical_results(results_pq: Path) -> pd.DataFrame:
    df = pd.read_parquet(results_pq)
    mapped = df[df["canonical_model_id"].notna()].copy()
    mapped["canonical_model_id"] = mapped["canonical_model_id"].astype(str).str.strip()
    thinking_list = [_canonical_row_thinking(v) for v in mapped["thinking"]]
    mapped["action_key_str"] = [
        encode_action_key((mid, th))  # type: ignore[arg-type]
        for mid, th in zip(mapped["canonical_model_id"].tolist(), thinking_list)
    ]
    return mapped


def impute_missing_costs(
    df: pd.DataFrame,
    pricing: Mapping[str, Mapping[str, float]],
    *,
    reference_medians: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, int, dict[str, float]]:
    """Conservatively impute missing ``cost_usd`` (never $0.00) from train medians & peer ratios."""
    out = df.copy()
    obs_medians: dict[str, float] = {}
    if reference_medians is not None:
        obs_medians = {str(k): float(v) for k, v in reference_medians.items()}
    else:
        for mid, grp in out.groupby("canonical_model_id"):
            valid = grp["cost_usd"].dropna()
            if not valid.empty:
                obs_medians[str(mid)] = float(valid.median())

    for mid in sorted(out["canonical_model_id"].unique()):
        if mid not in obs_medians:
            entry = pricing.get(str(mid))
            if entry is not None:
                obs_medians[str(mid)] = max(
                    0.05, float(entry["in"]) * 0.05 + float(entry["out"]) * 0.05
                )
            else:
                obs_medians[str(mid)] = 0.50

    missing_mask = out["cost_usd"].isna() & out["pass_rate"].notna()
    n_imputed = int(missing_mask.sum())
    if n_imputed == 0:
        return out, 0, obs_medians

    peers_by_task: dict[str, list[tuple[str, float]]] = {}
    for _, row in out[out["cost_usd"].notna()].iterrows():
        peers_by_task.setdefault(str(row["task_id"]), []).append(
            (str(row["canonical_model_id"]), float(row["cost_usd"]))
        )

    for idx in out.index[missing_mask]:
        tid = str(out.at[idx, "task_id"])
        mid = str(out.at[idx, "canonical_model_id"])
        med_val = obs_medians[mid]
        scaled_vals: list[float] = []
        mid_price = pricing.get(mid)
        if mid_price is not None and float(mid_price["out"]) > 0.0:
            for peer_mid, peer_cost in peers_by_task.get(tid, []):
                peer_price = pricing.get(peer_mid)
                if peer_price is not None and float(peer_price["out"]) > 0.0:
                    ratio = float(mid_price["out"]) / float(peer_price["out"])
                    scaled_vals.append(peer_cost * ratio)
        peer_est = float(np.median(scaled_vals)) if scaled_vals else 0.0
        out.at[idx, "cost_usd"] = max(med_val, peer_est)

    return out, n_imputed, obs_medians


def _extract_feature_matrix(
    feat_df: pd.DataFrame,
    task_ids: Sequence[str],
    questions: Sequence[QuestionSpec],
) -> np.ndarray:
    indexed = feat_df.set_index("task_id")
    missing_tids = [tid for tid in task_ids if tid not in indexed.index]
    if missing_tids:
        raise ValueError(
            f"clef_features.parquet missing {len(missing_tids)} task_ids, e.g. {missing_tids[:3]}"
        )
    cols = [feature_col_name(q.id, opt) for q in questions for opt in q.options]
    missing_cols = [c for c in cols if c not in indexed.columns]
    if missing_cols:
        raise ValueError(f"clef_features.parquet missing feature columns: {missing_cols[:5]}")
    mat = indexed.loc[list(task_ids), cols].to_numpy(dtype=np.float64)
    if np.isnan(mat).any():
        raise ValueError("clef_features.parquet contains NaN values in selected question columns")
    return mat


def _build_cv_folds(
    piv_pass: pd.DataFrame,
    strong_action_str: str,
    flash_action_str: str,
    groups: np.ndarray,
    n_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    max_group_splits = min(n_folds, len(unique_groups))
    if max_group_splits < 2:
        raise ValueError(
            f"Need at least 2 distinct group_key values for grouped CV, got {len(unique_groups)}"
        )

    candidate_cols = [strong_action_str]
    if flash_action_str != strong_action_str and flash_action_str in piv_pass.columns:
        candidate_cols.append(flash_action_str)
    candidate_cols.extend(
        c for c in piv_pass.columns if c not in {strong_action_str, flash_action_str}
    )
    for col in candidate_cols:
        y_raw = piv_pass[col].to_numpy(dtype=np.float64)
        med = float(np.nanmedian(y_raw)) if np.isnan(y_raw).any() else 0.5
        y_filled = np.where(np.isnan(y_raw), med, y_raw)
        y_bin = (y_filled >= 0.5).astype(int)
        pos_groups = len(np.unique(groups[y_bin == 1]))
        neg_groups = len(np.unique(groups[y_bin == 0]))
        actual_splits = min(n_folds, len(unique_groups), pos_groups, neg_groups)
        if actual_splits >= 2:
            splitter = StratifiedGroupKFold(
                n_splits=actual_splits, shuffle=True, random_state=seed
            )
            return [(tr, va) for tr, va in splitter.split(np.zeros_like(y_bin), y_bin, groups)]

    splitter_gkf = GroupKFold(n_splits=max_group_splits)
    return [(tr, va) for tr, va in splitter_gkf.split(np.zeros(len(groups)), groups=groups)]


def _fit_joint_tree_payload(
    family: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    *,
    max_depth: int,
    min_samples_leaf: int,
    prior_alpha: float,
    seed: int,
) -> dict[str, Any]:
    priors = np.nanmean(Y_tr, axis=0)
    priors = np.where(np.isnan(priors), 0.5, priors)
    # Impute NaN ONLY inside the multi-output splitting target; leaf posteriors mask NaNs strictly.
    Y_split = np.where(np.isnan(Y_tr), priors[None, :], Y_tr)
    eff_leaf = max(1, min(min_samples_leaf, max(1, len(X_tr) // 8)))
    tree = DecisionTreeRegressor(
        max_depth=max_depth, min_samples_leaf=eff_leaf, random_state=seed
    )
    tree.fit(X_tr, Y_split)

    leaf_ids = tree.apply(X_tr)
    n_actions = Y_tr.shape[1]
    leaf_posteriors: dict[int, np.ndarray] = {}
    for lid in np.unique(leaf_ids):
        in_leaf = leaf_ids == lid
        post = np.empty(n_actions, dtype=np.float64)
        for j in range(n_actions):
            vals = Y_tr[in_leaf, j]
            obs = vals[~np.isnan(vals)]
            post[j] = (float(np.sum(obs)) + prior_alpha * priors[j]) / (
                len(obs) + prior_alpha
            )
        leaf_posteriors[int(lid)] = np.clip(post, 0.0, 1.0)

    return {
        "family": family,
        "estimator": tree,
        "leaf_posteriors": leaf_posteriors,
        "priors": priors,
    }


def _fit_knn_payload(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    groups_tr: np.ndarray,
    *,
    k_neighbors: int,
    prior_alpha: float,
    dist_eps: float,
) -> dict[str, Any]:
    priors = np.nanmean(Y_tr, axis=0)
    priors = np.where(np.isnan(priors), 0.5, priors)
    scaler = StandardScaler().fit(X_tr)
    Z_train = scaler.transform(X_tr)
    return {
        "family": "cross_source_knn_12",
        "scaler": scaler,
        "Z_train": np.asarray(Z_train, dtype=np.float64),
        "Y_train": np.asarray(Y_tr, dtype=np.float64),
        "train_groups": np.asarray(groups_tr, dtype=object),
        "priors": priors,
        "k_neighbors": int(k_neighbors),
        "prior_alpha": float(prior_alpha),
        "dist_eps": float(dist_eps),
    }


def _fit_logreg_payload(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    *,
    reg_c: float,
    seed: int,
) -> dict[str, Any]:
    priors = np.nanmean(Y_tr, axis=0)
    priors = np.where(np.isnan(priors), 0.5, priors)
    estimators: list[LogisticRegression | None] = []
    for j in range(Y_tr.shape[1]):
        y_col = Y_tr[:, j]
        mask = ~np.isnan(y_col)
        if int(mask.sum()) < 4:
            estimators.append(None)
            continue
        X_obs = X_tr[mask]
        y_obs = np.clip(y_col[mask], 0.0, 1.0)
        # Expand fractional multi-trial pass_rate into exact binomial sample-weighted rows.
        rows_x: list[np.ndarray] = []
        rows_y: list[int] = []
        rows_w: list[float] = []
        for row_x, p_val in zip(X_obs, y_obs):
            if p_val > 0.0:
                rows_x.append(row_x)
                rows_y.append(1)
                rows_w.append(float(p_val))
            if (1.0 - p_val) > 0.0:
                rows_x.append(row_x)
                rows_y.append(0)
                rows_w.append(float(1.0 - p_val))
        if len(set(rows_y)) < 2:
            estimators.append(None)
            continue
        lr = LogisticRegression(C=reg_c, solver="lbfgs", max_iter=1000, random_state=seed)
        lr.fit(
            np.asarray(rows_x, dtype=np.float64),
            np.asarray(rows_y, dtype=int),
            sample_weight=np.asarray(rows_w, dtype=np.float64),
        )
        estimators.append(lr)
    return {
        "family": "l2_logreg",
        "estimators": estimators,
        "priors": priors,
        "reg_c": float(reg_c),
    }


def _fit_family_model(
    family: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    groups_tr: np.ndarray,
    params: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    if family in ("sparse_tree_1_2", "shallow_tree_d4"):
        return _fit_joint_tree_payload(
            family,
            X_tr,
            Y_tr,
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            prior_alpha=float(params["prior_alpha"]),
            seed=seed,
        )
    if family == "cross_source_knn_12":
        return _fit_knn_payload(
            X_tr,
            Y_tr,
            groups_tr,
            k_neighbors=int(params["k_neighbors"]),
            prior_alpha=float(params["prior_alpha"]),
            dist_eps=float(params["dist_eps"]),
        )
    if family == "l2_logreg":
        return _fit_logreg_payload(X_tr, Y_tr, reg_c=float(params["reg_c"]), seed=seed)
    raise ValueError(f"Unknown policy family {family!r}")


def _build_candidate_action_subsets(
    actions: Sequence[str],
    piv_pass: pd.DataFrame,
    piv_cost: pd.DataFrame,
    strong_anchor_str: str,
    flash_anchor_str: str,
) -> dict[str, list[str]]:
    stats: dict[str, tuple[int, float, float]] = {}
    for act in actions:
        valid = piv_pass[act].notna()
        cnt = int(valid.sum())
        mean_p = float(piv_pass.loc[valid, act].mean()) if cnt > 0 else 0.0
        mean_c = float(piv_cost.loc[valid, act].mean()) if cnt > 0 else float("inf")
        stats[act] = (cnt, mean_p, mean_c)

    max_cov = max(v[0] for v in stats.values())
    raw_subsets: list[tuple[str, list[str]]] = []

    raw_subsets.append(("all_observed", sorted(actions)))

    high_cov = sorted(a for a in actions if stats[a][0] >= 0.85 * max_cov)
    if len(high_cov) >= 2:
        raw_subsets.append(("high_coverage", high_cov))

    # Drop strictly cost-dominated expensive models (more expensive and no better than strong anchor)
    _, strong_p, strong_c = stats[strong_anchor_str]
    pruned_expensive = sorted(
        a
        for a in actions
        if a in (flash_anchor_str, strong_anchor_str)
        or not (stats[a][2] > strong_c and stats[a][1] <= strong_p)
    )
    if len(pruned_expensive) >= 2:
        raw_subsets.append(("pruned_dominated", pruned_expensive))

    # Pareto frontier over (mean_cost, -mean_pass_rate) plus anchors
    pareto: list[str] = []
    for a in actions:
        _, pa, ca = stats[a]
        dominated = any(
            b != a and stats[b][2] <= ca and stats[b][1] >= pa and (stats[b][2] < ca or stats[b][1] > pa)
            for b in actions
        )
        if not dominated or a in (flash_anchor_str, strong_anchor_str):
            pareto.append(a)
    raw_subsets.append(("pareto_and_anchors", sorted(set(pareto))))

    core_2 = sorted({flash_anchor_str, strong_anchor_str})
    raw_subsets.append(("core_anchors", core_2))

    # Core + single most cost-effective intermediate action
    _, flash_p, flash_c = stats[flash_anchor_str]
    mids = [
        a
        for a in actions
        if a not in {flash_anchor_str, strong_anchor_str}
        and stats[a][1] > flash_p
        and stats[a][2] < strong_c
    ]
    if mids:
        best_mid = max(
            mids,
            key=lambda a: (
                (stats[a][1] - flash_p) / max(stats[a][2] - flash_c, 0.05),
                stats[a][1],
            ),
        )
        raw_subsets.append(("core_plus_best_mid", sorted({flash_anchor_str, best_mid, strong_anchor_str})))

    deduped: dict[str, list[str]] = {}
    seen_tuples: set[tuple[str, ...]] = set()
    for name, subset in raw_subsets:
        key = tuple(subset)
        if key not in seen_tuples and len(subset) >= 2:
            seen_tuples.add(key)
            deduped[name] = subset
    return deduped


def _evaluate_oof_subset(
    s_hat_oof: np.ndarray,
    all_actions: Sequence[str],
    subset_actions: Sequence[str],
    piv_pass: pd.DataFrame,
    piv_cost: pd.DataFrame,
    mean_cost_by_action: Mapping[str, float],
    proxy_pen_by_action: Mapping[str, float],
    rework_cost: float,
    classifier_cost_usd: float,
) -> tuple[float, float, float, int]:
    """Evaluate OOF routing without oracle NaN peeking, falling back down ranked chain if needed."""
    act_idx = {a: idx for idx, a in enumerate(all_actions)}
    passes: list[float] = []
    costs: list[float] = []
    fallbacks = 0

    for i in range(len(piv_pass)):
        row_pass = piv_pass.iloc[i]
        row_cost = piv_cost.iloc[i]
        ranked = sorted(
            subset_actions,
            key=lambda a: (
                classifier_cost_usd
                + mean_cost_by_action[a]
                + (1.0 - float(s_hat_oof[i, act_idx[a]])) * rework_cost
                + proxy_pen_by_action[a],
                mean_cost_by_action[a],
                a,
            ),
        )
        chosen_exec = next((a for a in ranked if not np.isnan(row_pass[a])), None)
        if chosen_exec is None:
            continue
        if chosen_exec != ranked[0]:
            fallbacks += 1
        passes.append(float(row_pass[chosen_exec]))
        costs.append(float(row_cost[chosen_exec]) + classifier_cost_usd)

    if not passes:
        return 0.0, float("inf"), float("inf"), fallbacks
    mean_pass = float(np.mean(passes))
    mean_cost = float(np.mean(costs))
    tot_succ = float(np.sum(passes))
    tot_cost = float(np.sum(costs))
    cps = tot_cost / tot_succ if tot_succ > 0.0 else float("inf")
    return mean_pass, mean_cost, cps, fallbacks


def _extract_critical_questions(
    family: str,
    model_payload: Mapping[str, Any],
    questions: Sequence[QuestionSpec],
    X_train: np.ndarray,
    Y_train: np.ndarray,
) -> list[str]:
    """Extract critical question IDs actually split on or top-weighted by the fitted model."""
    n_q = len(questions)
    if n_q == 0:
        return []
    dims_per_q = [len(q.options) for q in questions]
    col_to_q: list[int] = []
    for q_idx, d in enumerate(dims_per_q):
        col_to_q.extend([q_idx] * d)

    if family in ("sparse_tree_1_2", "shallow_tree_d4"):
        tree = model_payload["estimator"]
        features = tree.tree_.feature
        importances = getattr(tree, "feature_importances_", None)
        q_scores = np.zeros(n_q, dtype=np.float64)
        used_order: list[int] = []
        for feat_idx in features:
            if feat_idx >= 0:
                q_idx = col_to_q[int(feat_idx)]
                if q_idx not in used_order:
                    used_order.append(q_idx)
        if importances is not None:
            for col_idx, imp in enumerate(importances):
                q_scores[col_to_q[col_idx]] += float(imp)
        if used_order:
            ordered = sorted(used_order, key=lambda idx: (-q_scores[idx], idx))
            return [questions[idx].id for idx in ordered]

    if family == "l2_logreg":
        estimators = model_payload["estimators"]
        q_scores = np.zeros(n_q, dtype=np.float64)
        for est in estimators:
            if est is None:
                continue
            coefs = np.abs(est.coef_[0])
            for col_idx, w in enumerate(coefs):
                q_scores[col_to_q[col_idx]] = max(q_scores[col_to_q[col_idx]], float(w))
        if np.any(q_scores > 0.0):
            ranked = sorted(range(n_q), key=lambda idx: (-q_scores[idx], idx))
            return [questions[idx].id for idx in ranked[: min(3, n_q)]]

    # Fallback / cross_source_knn_12: rank questions by univariate correlation with action pass rates.
    q_corrs = np.zeros(n_q, dtype=np.float64)
    offset = 0
    for q_idx, q in enumerate(questions):
        yes_col = X_train[:, offset]  # first option ('yes')
        offset += len(q.options)
        if np.std(yes_col) < 1e-9:
            continue
        best_r = 0.0
        for j in range(Y_train.shape[1]):
            y_j = Y_train[:, j]
            mask = ~np.isnan(y_j)
            if int(mask.sum()) >= 4 and np.std(y_j[mask]) > 1e-9 and np.std(yes_col[mask]) > 1e-9:
                r = abs(float(np.corrcoef(yes_col[mask], y_j[mask])[0, 1]))
                if np.isfinite(r):
                    best_r = max(best_r, r)
        q_corrs[q_idx] = best_r
    ranked = sorted(range(n_q), key=lambda idx: (-q_corrs[idx], idx))
    top_k = 1 if family == "sparse_tree_1_2" else min(3, n_q)
    return [questions[idx].id for idx in ranked[:top_k]]


def _build_alias_table(
    model_mapping: Mapping[str, Mapping[str, Any]],
    active_actions: Sequence[str],
) -> dict[str, str]:
    active_set = set(active_actions)
    aliases: dict[str, str] = {}
    for raw_name, entry in sorted(model_mapping.items()):
        canon = entry.get("canonical_model_id")
        if not canon:
            continue
        thinking = normalize_thinking(entry.get("thinking"))
        encoded = encode_action_key((str(canon), thinking))  # type: ignore[arg-type]
        if encoded in active_set and raw_name != str(canon):
            aliases[str(raw_name)] = encoded
    return aliases


def train_and_select_policy(
    results_pq: Path,
    features_pq: Path,
    manifest_path: Path,
    questions: list[QuestionSpec],
    pricing_path: Path,
    model_mapping_path: Path,
    out_bundle_dir: Path,
    seed: int = 42,
    *,
    classifier_cost_usd: float = 0.0002,
    n_folds: int = 5,
    max_cv_drop_pp: float = 1.0,
    allowed_families: Sequence[str] = POLICY_FAMILIES,
    allowed_subsets: Sequence[str] | None = None,
    cache_cfg: CacheControlConfig | None = None,
) -> TrainingReport:
    """Train and select among 4 policy families strictly on ``cv_train`` and freeze deterministic bundle."""
    if not questions:
        raise ValueError("questions must be non-empty")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cv_task_ids = sorted(str(t) for t in manifest["splits"]["cv_train"])
    assert_no_split_leakage(cv_task_ids, manifest_path, allowed_splits={"cv_train"})

    pricing = _load_pricing_table(pricing_path)
    model_mapping = _load_model_mapping(model_mapping_path)
    effective_cache_cfg = cache_cfg or CacheControlConfig()

    # Load and strictly isolate to cv_train BEFORE any computation.
    all_mapped = _load_canonical_results(results_pq)
    cv_df = all_mapped[all_mapped["task_id"].isin(cv_task_ids)].copy()
    if cv_df.empty:
        raise ValueError("No canonical benchmark rows found for cv_train split")

    cv_df, n_imputed, train_cost_medians = impute_missing_costs(cv_df, pricing)

    piv_pass = cv_df.pivot(
        index="task_id", columns="action_key_str", values="pass_rate"
    ).reindex(cv_task_ids)
    piv_cost = cv_df.pivot(
        index="task_id", columns="action_key_str", values="cost_usd"
    ).reindex(cv_task_ids)
    piv_lat = cv_df.pivot(
        index="task_id", columns="action_key_str", values="latency_sec"
    ).reindex(cv_task_ids)

    all_actions = sorted(str(c) for c in piv_pass.columns)
    if len(all_actions) < 2:
        raise ValueError(f"Need at least 2 actions in cv_train, found {all_actions}")

    # Identify flash and strong anchors from cv_train statistics (with standard defaults if present).
    mean_pass_by_action = {a: float(piv_pass[a].mean()) for a in all_actions}
    mean_cost_by_action = {a: float(piv_cost[a].mean()) for a in all_actions}
    mean_lat_by_action = {
        a: float(piv_lat[a].fillna(piv_lat[a].median()).mean()) if piv_lat[a].notna().any() else 0.0
        for a in all_actions
    }
    proxy_pen_by_action = {
        a: float(cv_df[cv_df["action_key_str"] == a]["proxy_penalty_usd"].max())
        for a in all_actions
    }
    cov_by_action = {a: int(piv_pass[a].notna().sum()) for a in all_actions}

    preferred_strong = encode_action_key(("claude-opus-5-5", "max"))
    if preferred_strong in all_actions and cov_by_action[preferred_strong] >= 0.85 * len(cv_task_ids):
        strong_anchor_str = preferred_strong
    else:
        strong_anchor_str = max(
            all_actions,
            key=lambda a: (cov_by_action[a] >= 0.85 * max(cov_by_action.values()), mean_pass_by_action[a], -mean_cost_by_action[a]),
        )

    preferred_flash = encode_action_key(("deepseek-flash", None))
    if preferred_flash in all_actions:
        flash_anchor_str = preferred_flash
    else:
        flash_anchor_str = min(all_actions, key=lambda a: (mean_cost_by_action[a], a))

    strong_valid = piv_pass[strong_anchor_str].notna()
    strong_cv_pass = float(piv_pass.loc[strong_valid, strong_anchor_str].mean())
    strong_cv_succ = float(piv_pass.loc[strong_valid, strong_anchor_str].sum())
    strong_cv_cost_total = float(piv_cost.loc[strong_valid, strong_anchor_str].sum())
    strong_cv_cps = strong_cv_cost_total / strong_cv_succ if strong_cv_succ > 0 else float("inf")

    feat_df = pd.read_parquet(features_pq)
    feat_cv = feat_df[feat_df["task_id"].isin(cv_task_ids)].copy()
    X_cv = _extract_feature_matrix(feat_cv, cv_task_ids, questions)
    Y_cv = piv_pass[all_actions].to_numpy(dtype=np.float64)
    groups_cv = np.array([str(manifest["task_to_group"][tid]) for tid in cv_task_ids], dtype=object)

    folds = _build_cv_folds(
        piv_pass, strong_anchor_str, flash_anchor_str, groups_cv, n_folds=n_folds, seed=seed
    )
    subsets = _build_candidate_action_subsets(
        all_actions, piv_pass, piv_cost, strong_anchor_str, flash_anchor_str
    )
    if allowed_subsets is not None:
        allowed_sub_set = set(allowed_subsets)
        subsets = {k: v for k, v in subsets.items() if k in allowed_sub_set}
        if not subsets:
            raise ValueError(f"No matching subsets in allowed_subsets={list(allowed_subsets)}")
    active_families = tuple(f for f in allowed_families if f in POLICY_FAMILIES)
    if not active_families:
        raise ValueError(f"No valid families in allowed_families={list(allowed_families)}")

    cost_span = max(0.1, mean_cost_by_action[strong_anchor_str] - mean_cost_by_action[flash_anchor_str])
    rework_grid = [round(cost_span * mult, 4) for mult in (2.0, 3.5, 5.0, 7.0, 10.0, 14.0)]

    family_configs: dict[str, list[dict[str, Any]]] = {
        "sparse_tree_1_2": [
            {"max_depth": 1, "min_samples_leaf": 6, "prior_alpha": 3.0},
            {"max_depth": 1, "min_samples_leaf": 10, "prior_alpha": 3.0},
            {"max_depth": 2, "min_samples_leaf": 6, "prior_alpha": 3.0},
            {"max_depth": 2, "min_samples_leaf": 10, "prior_alpha": 3.0},
        ],
        "shallow_tree_d4": [
            {"max_depth": 3, "min_samples_leaf": 5, "prior_alpha": 3.0},
            {"max_depth": 4, "min_samples_leaf": 5, "prior_alpha": 3.0},
            {"max_depth": 4, "min_samples_leaf": 8, "prior_alpha": 3.0},
        ],
        "cross_source_knn_12": [
            {"k_neighbors": 12, "prior_alpha": 4.0, "dist_eps": 0.1},
            {"k_neighbors": 12, "prior_alpha": 2.0, "dist_eps": 0.1},
        ],
        "l2_logreg": [
            {"reg_c": 0.1},
            {"reg_c": 0.25},
            {"reg_c": 1.0},
        ],
    }

    all_evaluations: list[CandidateEvaluation] = []
    best_per_family: dict[str, CandidateEvaluation] = {}

    def _ranking_key(ev: CandidateEvaluation) -> tuple[Any, ...]:
        if ev.feasible_within_safety_margin:
            tier = 0
        elif ev.feasible_within_3pp:
            tier = 1
        else:
            tier = 2
        return (
            tier,
            round(ev.cv_cost_per_successful_task, 6)
            if tier < 2
            else -round(ev.cv_pass_rate, 6),
            -round(ev.cv_pass_rate, 6),
            _FAMILY_COMPLEXITY_RANK[ev.family],
            len(ev.active_actions),
            ev.subset_name,
            json.dumps(ev.hyperparams, sort_keys=True),
            ev.rework_cost_usd,
        )

    safety_margin = max(0.0, float(max_cv_drop_pp)) / 100.0
    subset_indices_map = {
        subset_name: [all_actions.index(a) for a in subset_actions]
        for subset_name, subset_actions in subsets.items()
    }

    def _record_subset_evals(
        *,
        family: str,
        params: Mapping[str, Any],
        subset_name: str,
        subset_actions: Sequence[str],
        oof_sub: np.ndarray,
        fam_evals: list[CandidateEvaluation],
    ) -> None:
        for rew in rework_grid:
            p_rate, m_cost, cps, fb = _evaluate_oof_subset(
                oof_sub,
                subset_actions,
                subset_actions,
                piv_pass,
                piv_cost,
                mean_cost_by_action,
                proxy_pen_by_action,
                rew,
                classifier_cost_usd,
            )
            dp_pp = (p_rate - strong_cv_pass) * 100.0
            cred_pct = (
                (1.0 - cps / strong_cv_cps) * 100.0
                if strong_cv_cps > 0.0 and np.isfinite(cps)
                else 0.0
            )
            ev = CandidateEvaluation(
                family=family,
                subset_name=subset_name,
                active_actions=list(subset_actions),
                hyperparams=dict(params),
                rework_cost_usd=float(rew),
                cv_pass_rate=round(p_rate, 6),
                cv_delta_pass_pp=round(dp_pp, 4),
                cv_mean_cost_usd=round(m_cost, 6),
                cv_cost_per_successful_task=round(cps, 6),
                cv_cost_reduction_pct=round(cred_pct, 4),
                cv_fallback_count=fb,
                feasible_within_safety_margin=(p_rate >= strong_cv_pass - safety_margin),
                feasible_within_3pp=(p_rate >= strong_cv_pass - 0.03),
            )
            fam_evals.append(ev)
            all_evaluations.append(ev)

    for family in active_families:
        fam_evals: list[CandidateEvaluation] = []
        is_joint_tree = family in ("sparse_tree_1_2", "shallow_tree_d4")
        for params in family_configs[family]:
            if is_joint_tree:
                # Joint multi-output trees MUST be fit per subset's exact Y_sub columns in CV
                # so CV tree splits align 100% with the final retrained bundle on Y_winner.
                for subset_name, subset_actions in subsets.items():
                    sub_indices = subset_indices_map[subset_name]
                    Y_sub = Y_cv[:, sub_indices]
                    oof_sub = np.zeros((len(cv_task_ids), len(subset_actions)), dtype=np.float64)
                    for tr_idx, va_idx in folds:
                        payload = _fit_family_model(
                            family,
                            X_cv[tr_idx],
                            Y_sub[tr_idx],
                            groups_cv[tr_idx],
                            params,
                            seed=seed,
                        )
                        oof_sub[va_idx] = predict_policy_scores_matrix(
                            payload, X_cv[va_idx], query_groups=groups_cv[va_idx]
                        )
                    _record_subset_evals(
                        family=family,
                        params=params,
                        subset_name=subset_name,
                        subset_actions=subset_actions,
                        oof_sub=oof_sub,
                        fam_evals=fam_evals,
                    )
            else:
                oof_scores = np.zeros((len(cv_task_ids), len(all_actions)), dtype=np.float64)
                for tr_idx, va_idx in folds:
                    payload = _fit_family_model(
                        family,
                        X_cv[tr_idx],
                        Y_cv[tr_idx],
                        groups_cv[tr_idx],
                        params,
                        seed=seed,
                    )
                    oof_scores[va_idx] = predict_policy_scores_matrix(
                        payload, X_cv[va_idx], query_groups=groups_cv[va_idx]
                    )
                for subset_name, subset_actions in subsets.items():
                    sub_indices = subset_indices_map[subset_name]
                    _record_subset_evals(
                        family=family,
                        params=params,
                        subset_name=subset_name,
                        subset_actions=subset_actions,
                        oof_sub=oof_scores[:, sub_indices],
                        fam_evals=fam_evals,
                    )

        best_per_family[family] = min(fam_evals, key=_ranking_key)

    winner = min(all_evaluations, key=_ranking_key)
    winner_actions = list(winner.active_actions)
    winner_indices = [all_actions.index(a) for a in winner_actions]
    Y_winner = Y_cv[:, winner_indices]

    final_model_payload = _fit_family_model(
        winner.family,
        X_cv,
        Y_winner,
        groups_cv,
        winner.hyperparams,
        seed=seed,
    )
    critical_qids = _extract_critical_questions(
        winner.family, final_model_payload, questions, X_cv, Y_winner
    )

    out_dir = Path(out_bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions_out_path = out_dir / "questions.json"
    questions_sha = compute_questions_sha256(questions)
    questions_doc = {
        "schema_version": "1.0",
        "questions": [q.model_dump() for q in questions],
        "questions_sha256": questions_sha,
    }
    questions_out_path.write_text(
        json.dumps(questions_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    model_out_path = out_dir / "model.joblib"
    joblib.dump(final_model_payload, model_out_path, compress=0)
    model_bytes = model_out_path.read_bytes()

    alias_table = _build_alias_table(model_mapping, winner_actions)
    policy_version = out_dir.name or "v1"

    policy_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "winner_family": winner.family,
        "winner_subset_name": winner.subset_name,
        "winner_hyperparams": dict(winner.hyperparams),
        "active_actions": winner_actions,
        "strong_anchor_action": strong_anchor_str,
        "flash_anchor_action": flash_anchor_str,
        "critical_question_ids": critical_qids,
        "classifier_cost_usd": float(classifier_cost_usd),
        "offline_rework_cost_usd": float(winner.rework_cost_usd),
        "expected_task_costs_usd": {a: round(mean_cost_by_action[a], 6) for a in winner_actions},
        "expected_latencies_sec": {a: round(mean_lat_by_action[a], 4) for a in winner_actions},
        "proxy_penalties": {a: round(proxy_pen_by_action[a], 6) for a in winner_actions},
        "imputed_cost_medians_usd": {
            k: round(v, 6) for k, v in sorted(train_cost_medians.items())
        },
        "alias_table": alias_table,
        "cache_control_config": {
            "downgrade_suppress_tokens": effective_cache_cfg.downgrade_suppress_tokens,
            "hysteresis_rel_margin": effective_cache_cfg.hysteresis_rel_margin,
            "hysteresis_abs_usd": effective_cache_cfg.hysteresis_abs_usd,
            "same_family_penalty_factor": effective_cache_cfg.same_family_penalty_factor,
            "cross_endpoint_penalty_factor": effective_cache_cfg.cross_endpoint_penalty_factor,
            "thinking_switch_breaks_cache": effective_cache_cfg.thinking_switch_breaks_cache,
            "rebound_prob": effective_cache_cfg.rebound_prob,
            "critical_unclear_threshold": effective_cache_cfg.critical_unclear_threshold,
            "default_rework_cost_usd": effective_cache_cfg.default_rework_cost_usd,
            "default_latency_weight": effective_cache_cfg.default_latency_weight,
            "base_switch_friction_usd": effective_cache_cfg.base_switch_friction_usd,
        },
        "pricing_table": {
            k: {pk: float(pv) for pk, pv in sorted(v.items())}
            for k, v in sorted(pricing.items())
        },
        "questions_sha256": questions_sha,
        "dataset_manifest_sha256": str(manifest.get("payload_sha256", "")),
        "seed": int(seed),
        "cv_summary": {
            "n_tasks": len(cv_task_ids),
            "n_folds": len(folds),
            "max_cv_drop_pp": float(max_cv_drop_pp),
            "strong_anchor_cv_pass_rate": round(strong_cv_pass, 6),
            "strong_anchor_cv_cost_per_success": round(strong_cv_cps, 6),
            "winner": winner.model_dump(),
            "best_per_family": {k: v.model_dump() for k, v in best_per_family.items()},
        },
    }

    bundle_sha256 = compute_bundle_sha256(policy_payload, questions_sha, model_bytes)
    policy_payload["bundle_sha256"] = bundle_sha256

    (out_dir / "routing_policy.json").write_text(
        json.dumps(policy_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest_out = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "bundle_sha256": bundle_sha256,
        "questions_sha256": questions_sha,
        "model_joblib_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "dataset_manifest_sha256": str(manifest.get("payload_sha256", "")),
        "winner_family": winner.family,
        "winner_subset_name": winner.subset_name,
        "active_actions": winner_actions,
        "critical_question_ids": critical_qids,
        "cv_train_n_tasks": len(cv_task_ids),
        "seed": int(seed),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_out, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return TrainingReport(
        winner_family=winner.family,
        winner_subset_name=winner.subset_name,
        active_actions=winner_actions,
        critical_question_ids=critical_qids,
        family_candidates_evaluated=list(active_families),
        best_per_family=best_per_family,
        strong_anchor_action=strong_anchor_str,
        strong_anchor_cv_pass_rate=round(strong_cv_pass, 6),
        strong_anchor_cv_cost_per_success=round(strong_cv_cps, 6),
        winner_cv_pass_rate=winner.cv_pass_rate,
        winner_cv_cost_per_success=winner.cv_cost_per_successful_task,
        offline_rework_cost_usd=winner.rework_cost_usd,
        missing_costs_imputed=n_imputed,
        bundle_sha256=bundle_sha256,
        questions_sha256=questions_sha,
        out_bundle_dir=out_dir,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-bundle", type=Path, required=True, help="Output immutable bundle directory")
    parser.add_argument("--results", type=Path, default=Path("data/processed/benchmark_results.parquet"))
    parser.add_argument("--features", type=Path, default=Path("data/processed/clef_features.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset_split_manifest.json"))
    parser.add_argument("--questions", type=Path, default=Path("data/processed/questions.json"))
    parser.add_argument("--pricing", type=Path, default=Path("data/pricing_table.json"))
    parser.add_argument("--mapping", type=Path, default=Path("data/model_mapping.json"))
    parser.add_argument("--classifier-cost", type=float, default=0.0002)
    parser.add_argument("--max-cv-drop-pp", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    questions, _ = load_frozen_questions(args.questions)
    report = train_and_select_policy(
        results_pq=args.results,
        features_pq=args.features,
        manifest_path=args.manifest,
        questions=questions,
        pricing_path=args.pricing,
        model_mapping_path=args.mapping,
        out_bundle_dir=args.freeze_bundle,
        seed=args.seed,
        classifier_cost_usd=args.classifier_cost,
        max_cv_drop_pp=args.max_cv_drop_pp,
    )
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
