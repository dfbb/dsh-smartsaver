"""P3 4-baseline offline replay evaluator with strict intersection and Bootstrap 95% CI."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from control_plane.config_loader.loader import ActionKey, ExecutionAction
from control_plane.jev_client.client import QuestionSpec
from control_plane.policy_engine.cache_cost import CacheState
from control_plane.policy_engine.engine import (
    PolicyEngine,
    decode_action_key,
    encode_action_key,
)
from offline.ingest.pipeline import _load_pricing_table, assert_no_split_leakage
from offline.policy.trainer import _load_canonical_results, impute_missing_costs
from offline.selection.selector import feature_col_name, load_frozen_questions

_SMART_SIGNAL_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\b(architect\w*|design\w*|trade[- ]?off\w*|strategy)\b", re.I), 0.22),
    (re.compile(r"\b(secur\w*|audit\w*|vulnerab\w*|auth\w*|encrypt\w*)\b", re.I), 0.22),
    (re.compile(r"\b(investigat\w*|diagnos\w*|unknown|root[- ]?cause|anomal\w*)\b", re.I), 0.18),
    (re.compile(r"\b(plan\w*|migrat\w*|multi[- ]?step|ambig\w*|complex)\b", re.I), 0.18),
    (re.compile(r"\b(concurren\w*|async\w*|lock\w*|deadlock|race|protocol|rfc)\b", re.I), 0.16),
    (re.compile(r"\b(review|production|irreversible|deploy|kernel|compiler|solver)\b", re.I), 0.16),
    (re.compile(r"\b(prohibit\w*|offline|memory limit|latency|threshold)\b", re.I), 0.14),
)

_FAST_SIGNAL_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\b(typo|readme|docstring|comment|rename|format|translate)\b", re.I), 0.22),
    (re.compile(r"\b(routine|boilerplate|simple|sort|hello world|minor bug)\b", re.I), 0.20),
    (re.compile(r"\b(example|snippet|template|follow\w* pattern)\b", re.I), 0.15),
)


class BaselineArmMetrics(BaseModel):
    """Evaluated metrics and 95% Bootstrap confidence intervals for one baseline arm."""

    model_config = ConfigDict(frozen=True)

    arm_name: str
    n_tasks: int
    pass_rate: float
    pass_rate_ci95: tuple[float, float]
    delta_vs_strong_pp: float
    delta_vs_strong_ci95_pp: tuple[float, float]
    exec_cost_usd: float
    classifier_cost_usd: float
    total_cost_usd: float
    mean_cost_usd: float
    cost_per_successful_task: float
    cost_per_success_ci95: tuple[float, float]
    cost_reduction_vs_strong_pct: float
    action_counts: dict[str, int]
    fallback_count: int = 0


class SplitEvaluationScope(BaseModel):
    """Metrics across all 6 comparison arms for one evaluation scope (full vs strict intersection)."""

    model_config = ConfigDict(frozen=True)

    scope_name: str
    n_tasks: int
    models_present: list[str]
    strong_anchor_action: str
    strongest_individual_action: str
    strongest_individual_pass_rate: float
    arms: dict[str, BaselineArmMetrics]


class BaselineComparisonReport(BaseModel):
    """Complete P3 offline 4-baseline comparison report with metadata and both evaluation scopes."""

    model_config = ConfigDict(frozen=True)

    split: str
    bundle_dir: Path
    bundle_sha256: str
    winner_family: str
    shift_router_ref_commit: str
    shift_router_judge_prompt_sha256: str
    shift_router_theta: float
    missing_costs_imputed: int
    adaptive_classifier_cost_total_usd: float
    full_split: SplitEvaluationScope
    strict_intersection: SplitEvaluationScope
    out_report_path: Path | None = None


def _read_shift_router_reference(ref_dir: Path) -> tuple[str, str, float]:
    """Extract pinned commit SHA, JUDGE_PROMPT SHA-256, and EV threshold theta from reference repo."""
    rdir = Path(ref_dir)
    judge_path = rdir / "src" / "judge.ts"
    router_path = rdir / "src" / "router.ts"
    if not judge_path.is_file() or not router_path.is_file():
        raise FileNotFoundError(
            f"dsh-shift-router reference files missing under {rdir} (expected src/judge.ts & src/router.ts)"
        )

    judge_text = judge_path.read_text(encoding="utf-8")
    router_text = router_path.read_text(encoding="utf-8")

    match_prompt = re.search(
        r"export const JUDGE_PROMPT\s*=\s*`(.*?)`", judge_text, flags=re.DOTALL
    )
    prompt_body = match_prompt.group(1) if match_prompt else judge_text
    prompt_sha256 = hashlib.sha256(prompt_body.encode("utf-8")).hexdigest()

    # Default reworkPenalty=3 -> theta = 1 / 3 (aligns with router.ts & config.ts)
    theta = 1.0 / 3.0
    cfg_path = rdir / "src" / "config.ts"
    if "reworkPenalty" in router_text and cfg_path.is_file():
        cfg_text = cfg_path.read_text(encoding="utf-8")
        m_pen = re.search(r"reworkPenalty:.*?\.default\((\d+(?:\.\d+)?)\)", cfg_text)
        if m_pen and float(m_pen.group(1)) > 0.0:
            theta = 1.0 / float(m_pen.group(1))

    commit_sha = "uncommitted"
    if (rdir / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            commit_sha = proc.stdout.strip()
    if commit_sha == "uncommitted":
        commit_sha = hashlib.sha256((judge_text + router_text).encode("utf-8")).hexdigest()[:12]

    return commit_sha, prompt_sha256, theta


def _score_shift_router_judge(task_text: str, theta: float) -> tuple[bool, float]:
    """Deterministic offline reproduction of dsh-shift-router JUDGE_PROMPT + EV rule."""
    smart_score = 0.0
    for pattern, weight in _SMART_SIGNAL_PATTERNS:
        if pattern.search(task_text):
            smart_score += weight
    fast_score = 0.0
    for pattern, weight in _FAST_SIGNAL_PATTERNS:
        if pattern.search(task_text):
            fast_score += weight

    # Longer specifications with multi-constraint phrasing lean smart under JUDGE_PROMPT signals 3 & 4.
    if len(task_text) > 1800:
        smart_score += 0.14
    elif len(task_text) < 400 and smart_score == 0.0:
        fast_score += 0.15

    net = smart_score - fast_score
    p_smart = float(1.0 / (1.0 + np.exp(-3.0 * (net - 0.10))))
    tier_is_smart = p_smart >= 0.5
    confidence = p_smart if tier_is_smart else (1.0 - p_smart)
    # In router.ts: minConfidence=0.5 hold keeps default tier (fast), otherwise pSmart >= theta.
    use_smart = (confidence >= 0.5) and (p_smart >= theta)
    return use_smart, p_smart


def _action_to_execution_action(key: ActionKey) -> ExecutionAction:
    model_id, thinking = key
    lowered = model_id.lower()
    if lowered.startswith("claude"):
        return ExecutionAction(
            model_id=model_id,
            thinking=thinking,
            base_url="https://sudocode.run",
            auth_token="offline",
            llm_type="anthropic_message",
            max_output_tokens=None,
            model_family="claude",
            endpoint_family="sudocode.run:anthropic_message",
        )
    if lowered.startswith("gpt"):
        return ExecutionAction(
            model_id=model_id,
            thinking=thinking,
            base_url="https://sudocode.run",
            auth_token="offline",
            llm_type="openai_completion",
            max_output_tokens=None,
            model_family="gpt",
            endpoint_family="sudocode.run:openai_completion",
        )
    return ExecutionAction(
        model_id=model_id,
        thinking=thinking,
        base_url="https://api.deepseek.com/",
        auth_token="offline",
        llm_type="openai_completion",
        max_output_tokens=393216 if lowered == "deepseek-flash" else None,
        model_family=lowered.split("-", 1)[0],
        endpoint_family="api.deepseek.com:openai_completion",
    )


def _bootstrap_arm_metrics(
    *,
    arm_name: str,
    passes: np.ndarray,
    exec_costs: np.ndarray,
    clf_costs: np.ndarray,
    strong_passes: np.ndarray,
    strong_total_costs: np.ndarray,
    boot_indices: np.ndarray,
    action_counts: Mapping[str, int],
    fallback_count: int = 0,
) -> BaselineArmMetrics:
    n = len(passes)
    tot_costs = exec_costs + clf_costs
    pass_rate = float(np.mean(passes)) if n > 0 else 0.0
    exec_sum = float(np.sum(exec_costs))
    clf_sum = float(np.sum(clf_costs))
    tot_sum = float(np.sum(tot_costs))
    mean_cost = tot_sum / n if n > 0 else 0.0
    tot_succ = float(np.sum(passes))
    cps = tot_sum / tot_succ if tot_succ > 0.0 else float("inf")

    strong_pass_rate = float(np.mean(strong_passes)) if n > 0 else 0.0
    strong_succ = float(np.sum(strong_passes))
    strong_cps = float(np.sum(strong_total_costs)) / strong_succ if strong_succ > 0.0 else float("inf")

    delta_pp = (pass_rate - strong_pass_rate) * 100.0
    cost_red_pct = (1.0 - cps / strong_cps) * 100.0 if strong_cps > 0.0 and np.isfinite(cps) else 0.0

    # Paired bootstrap across rows of boot_indices: shape (n_bootstrap, n)
    b_passes = passes[boot_indices]
    b_strong_passes = strong_passes[boot_indices]
    b_tot_costs = tot_costs[boot_indices]

    b_pass_means = np.mean(b_passes, axis=1)
    b_delta_pp = (b_pass_means - np.mean(b_strong_passes, axis=1)) * 100.0
    b_succ_sums = np.sum(b_passes, axis=1)
    b_cost_sums = np.sum(b_tot_costs, axis=1)
    b_cps = np.where(b_succ_sums > 0.0, b_cost_sums / np.maximum(b_succ_sums, 1e-12), np.nan)

    pass_ci = (float(np.percentile(b_pass_means, 2.5)), float(np.percentile(b_pass_means, 97.5)))
    delta_ci = (float(np.percentile(b_delta_pp, 2.5)), float(np.percentile(b_delta_pp, 97.5)))
    valid_cps = b_cps[np.isfinite(b_cps)]
    if len(valid_cps) > 0:
        cps_ci = (float(np.percentile(valid_cps, 2.5)), float(np.percentile(valid_cps, 97.5)))
    else:
        cps_ci = (cps, cps)

    return BaselineArmMetrics(
        arm_name=arm_name,
        n_tasks=n,
        pass_rate=round(pass_rate, 6),
        pass_rate_ci95=(round(pass_ci[0], 6), round(pass_ci[1], 6)),
        delta_vs_strong_pp=round(delta_pp, 4),
        delta_vs_strong_ci95_pp=(round(delta_ci[0], 4), round(delta_ci[1], 4)),
        exec_cost_usd=round(exec_sum, 6),
        classifier_cost_usd=round(clf_sum, 6),
        total_cost_usd=round(tot_sum, 6),
        mean_cost_usd=round(mean_cost, 6),
        cost_per_successful_task=round(cps, 6),
        cost_per_success_ci95=(round(cps_ci[0], 6), round(cps_ci[1], 6)),
        cost_reduction_vs_strong_pct=round(cost_red_pct, 4),
        action_counts=dict(sorted(action_counts.items())),
        fallback_count=int(fallback_count),
    )


def _evaluate_scope(
    *,
    scope_name: str,
    task_ids: Sequence[str],
    piv_pass: pd.DataFrame,
    piv_cost: pd.DataFrame,
    piv_fail: pd.DataFrame,
    task_texts: Mapping[str, str],
    task_groups: Mapping[str, str],
    probs_by_task: Mapping[str, dict[str, dict[str, float]]],
    engine: PolicyEngine,
    candidate_actions: Sequence[ExecutionAction],
    strong_action_str: str,
    flash_action_str: str,
    strong_anchor_exec: ExecutionAction,
    shift_theta: float,
    n_bootstrap: int,
    seed: int,
) -> SplitEvaluationScope:
    tids = list(task_ids)
    n = len(tids)
    sub_p = piv_pass.loc[tids]
    sub_c = piv_cost.loc[tids]
    sub_f = piv_fail.loc[tids]
    models_present = sorted(c for c in sub_p.columns if sub_p[c].notna().any())

    strongest_ind = max(
        models_present,
        key=lambda a: (float(sub_p[a].mean()), a == strong_action_str),
    )
    strongest_ind_pass = float(sub_p[strongest_ind].mean())

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(n_bootstrap, n))

    def _resolve_row_model(tid: str, preferred_chain: Sequence[str]) -> tuple[str, bool]:
        row_p = sub_p.loc[tid]
        for idx, act in enumerate(preferred_chain):
            if act in row_p.index and not np.isnan(row_p[act]):
                return act, idx > 0
        # Ultimate fallback to any observed model on this task (prefer strong_action_str)
        if strong_action_str in row_p.index and not np.isnan(row_p[strong_action_str]):
            return strong_action_str, True
        for act in models_present:
            if not np.isnan(row_p[act]):
                return act, True
        raise ValueError(f"Task {tid!r} has zero observed canonical models")

    # 1. All Strong Anchor
    strong_passes = np.empty(n, dtype=np.float64)
    strong_costs = np.empty(n, dtype=np.float64)
    strong_counts: Counter[str] = Counter()
    strong_fbs = 0
    for i, tid in enumerate(tids):
        act, fb = _resolve_row_model(tid, [strong_action_str])
        strong_fbs += int(fb)
        strong_counts[act] += 1
        strong_passes[i] = float(sub_p.at[tid, act])
        strong_costs[i] = float(sub_c.at[tid, act])

    # 2. All Flash
    flash_passes = np.empty(n, dtype=np.float64)
    flash_costs = np.empty(n, dtype=np.float64)
    flash_counts: Counter[str] = Counter()
    flash_fbs = 0
    for i, tid in enumerate(tids):
        act, fb = _resolve_row_model(tid, [flash_action_str, strong_action_str])
        flash_fbs += int(fb)
        flash_counts[act] += 1
        flash_passes[i] = float(sub_p.at[tid, act])
        flash_costs[i] = float(sub_c.at[tid, act])

    # 3a. Failure Escalation: Single-Hop (observable timeout / format_error only, no oracle)
    fe_single_passes = np.empty(n, dtype=np.float64)
    fe_single_costs = np.empty(n, dtype=np.float64)
    fe_single_counts: Counter[str] = Counter()
    for i, tid in enumerate(tids):
        f_act, _ = _resolve_row_model(tid, [flash_action_str, strong_action_str])
        s_act, _ = _resolve_row_model(tid, [strong_action_str])
        p_f = float(sub_p.at[tid, f_act])
        c_f = float(sub_c.at[tid, f_act])
        p_s = float(sub_p.at[tid, s_act])
        c_s = float(sub_c.at[tid, s_act])
        ftype = str(sub_f.at[tid, f_act]) if pd.notna(sub_f.at[tid, f_act]) else "other"
        observable_fail = ftype in {"timeout", "format_error"}
        if observable_fail and p_f < 1.0:
            fe_single_passes[i] = min(1.0, p_f + (1.0 - p_f) * p_s)
            fe_single_costs[i] = c_f + (1.0 - p_f) * c_s
            fe_single_counts[f"{f_act}->{s_act}"] += 1
        else:
            fe_single_passes[i] = p_f
            fe_single_costs[i] = c_f
            fe_single_counts[f_act] += 1

    # 3b. Failure Escalation: Oracle Upper Bound (perfect detector triggers 1-hop on all 1-p_f)
    fe_oracle_passes = np.empty(n, dtype=np.float64)
    fe_oracle_costs = np.empty(n, dtype=np.float64)
    fe_oracle_counts: Counter[str] = Counter()
    for i, tid in enumerate(tids):
        f_act, _ = _resolve_row_model(tid, [flash_action_str, strong_action_str])
        s_act, _ = _resolve_row_model(tid, [strong_action_str])
        p_f = float(sub_p.at[tid, f_act])
        c_f = float(sub_c.at[tid, f_act])
        p_s = float(sub_p.at[tid, s_act])
        c_s = float(sub_c.at[tid, s_act])
        fe_oracle_passes[i] = min(1.0, p_f + (1.0 - p_f) * p_s)
        fe_oracle_costs[i] = c_f + (1.0 - p_f) * c_s
        fe_oracle_counts[f"{f_act}->{s_act}" if p_f < 1.0 else f_act] += 1

    # 4. Original dsh-shift-router baseline (pinned JUDGE_PROMPT + theta=1/3)
    sr_passes = np.empty(n, dtype=np.float64)
    sr_costs = np.empty(n, dtype=np.float64)
    sr_clf_costs = np.full(n, float(engine.classifier_cost_usd), dtype=np.float64)
    sr_counts: Counter[str] = Counter()
    sr_fbs = 0
    for i, tid in enumerate(tids):
        use_smart, _ = _score_shift_router_judge(task_texts[tid], shift_theta)
        chain = [strong_action_str, flash_action_str] if use_smart else [flash_action_str, strong_action_str]
        act, fb = _resolve_row_model(tid, chain)
        sr_fbs += int(fb)
        sr_counts[act] += 1
        sr_passes[i] = float(sub_p.at[tid, act])
        sr_costs[i] = float(sub_c.at[tid, act])

    # 5. Adaptive Router (PolicyEngine.choose on frozen bundle + classifier_cost_usd)
    ad_passes = np.empty(n, dtype=np.float64)
    ad_costs = np.empty(n, dtype=np.float64)
    ad_clf_costs = np.full(n, float(engine.classifier_cost_usd), dtype=np.float64)
    ad_counts: Counter[str] = Counter()
    ad_fbs = 0
    cold_state = CacheState(prefix_tokens=0, expected_new_tokens=0, seconds_since_last_turn=float("inf"))
    for i, tid in enumerate(tids):
        decision = engine.choose(
            probs_by_task[tid],
            candidate_actions,
            cold_state,
            strong_anchor=strong_anchor_exec,
            task_cost_overrides=engine.expected_task_costs,
            rework_cost_override=engine.offline_rework_cost_usd,
            query_group=task_groups[tid],
        )
        chain = [
            encode_action_key((decision.selected_model, decision.thinking)),
            *[
                encode_action_key((item["model_id"], item["thinking"]))  # type: ignore[arg-type]
                for item in decision.fallback_chain
            ],
        ]
        act, fb = _resolve_row_model(tid, chain)
        ad_fbs += int(fb)
        ad_counts[act] += 1
        ad_passes[i] = float(sub_p.at[tid, act])
        ad_costs[i] = float(sub_c.at[tid, act])

    zero_clf = np.zeros(n, dtype=np.float64)
    arms = {
        "all_flash": _bootstrap_arm_metrics(
            arm_name="all_flash",
            passes=flash_passes,
            exec_costs=flash_costs,
            clf_costs=zero_clf,
            strong_passes=strong_passes,
            strong_total_costs=strong_costs,
            boot_indices=boot_indices,
            action_counts=flash_counts,
            fallback_count=flash_fbs,
        ),
        "all_strong_anchor": _bootstrap_arm_metrics(
            arm_name="all_strong_anchor",
            passes=strong_passes,
            exec_costs=strong_costs,
            clf_costs=zero_clf,
            strong_passes=strong_passes,
            strong_total_costs=strong_costs,
            boot_indices=boot_indices,
            action_counts=strong_counts,
            fallback_count=strong_fbs,
        ),
        "failure_escalation_single_hop": _bootstrap_arm_metrics(
            arm_name="failure_escalation_single_hop",
            passes=fe_single_passes,
            exec_costs=fe_single_costs,
            clf_costs=zero_clf,
            strong_passes=strong_passes,
            strong_total_costs=strong_costs,
            boot_indices=boot_indices,
            action_counts=fe_single_counts,
        ),
        "failure_escalation_oracle_upper_bound": _bootstrap_arm_metrics(
            arm_name="failure_escalation_oracle_upper_bound",
            passes=fe_oracle_passes,
            exec_costs=fe_oracle_costs,
            clf_costs=zero_clf,
            strong_passes=strong_passes,
            strong_total_costs=strong_costs,
            boot_indices=boot_indices,
            action_counts=fe_oracle_counts,
        ),
        "original_dsh_shift_router": _bootstrap_arm_metrics(
            arm_name="original_dsh_shift_router",
            passes=sr_passes,
            exec_costs=sr_costs,
            clf_costs=sr_clf_costs,
            strong_passes=strong_passes,
            strong_total_costs=strong_costs,
            boot_indices=boot_indices,
            action_counts=sr_counts,
            fallback_count=sr_fbs,
        ),
        "adaptive_router": _bootstrap_arm_metrics(
            arm_name="adaptive_router",
            passes=ad_passes,
            exec_costs=ad_costs,
            clf_costs=ad_clf_costs,
            strong_passes=strong_passes,
            strong_total_costs=strong_costs,
            boot_indices=boot_indices,
            action_counts=ad_counts,
            fallback_count=ad_fbs,
        ),
    }

    return SplitEvaluationScope(
        scope_name=scope_name,
        n_tasks=n,
        models_present=models_present,
        strong_anchor_action=strong_action_str,
        strongest_individual_action=strongest_ind,
        strongest_individual_pass_rate=round(strongest_ind_pass, 6),
        arms=arms,
    )


def _format_markdown_report(report: BaselineComparisonReport) -> str:
    lines: list[str] = [
        f"# P3 4-Baseline Offline Evaluation Report (`{report.split}`)",
        "",
        f"- **Bundle:** `{report.bundle_dir}` (`sha256={report.bundle_sha256}`)",
        f"- **Winning Policy Family:** `{report.winner_family}`",
        f"- **`dsh-shift-router` Reference:** commit `{report.shift_router_ref_commit}` (`JUDGE_PROMPT sha256={report.shift_router_judge_prompt_sha256[:16]}...`, `theta={report.shift_router_theta:.4f}`)",
        f"- **Missing Cost Imputations:** `{report.missing_costs_imputed}` rows (conservatively imputed from `cv_train` medians & peer pricing ratios, never `$0.00`)",
        f"- **Total Adaptive Classifier Cost (`{report.split}`):** `${report.adaptive_classifier_cost_total_usd:.6f}`",
        "",
    ]
    for scope in (report.full_split, report.strict_intersection):
        lines.extend(
            [
                f"## Scope: `{scope.scope_name}` (`n={scope.n_tasks}` tasks)",
                "",
                f"- Strong Anchor: `{scope.strong_anchor_action}` | Strongest Individual Model on Scope: `{scope.strongest_individual_action}` (`pass_rate={scope.strongest_individual_pass_rate:.4f}`)",
                "",
                "| Arm | Pass Rate (95% CI) | Delta vs Strong (pp, 95% CI) | Cost / Success (95% CI) | Classifier Cost ($) | Cost Reduction | Fallbacks |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for arm_key in (
            "all_flash",
            "all_strong_anchor",
            "failure_escalation_single_hop",
            "failure_escalation_oracle_upper_bound",
            "original_dsh_shift_router",
            "adaptive_router",
        ):
            arm = scope.arms[arm_key]
            lines.append(
                f"| `{arm.arm_name}` | "
                f"{arm.pass_rate:.4f} [{arm.pass_rate_ci95[0]:.4f}, {arm.pass_rate_ci95[1]:.4f}] | "
                f"{arm.delta_vs_strong_pp:+.2f} [{arm.delta_vs_strong_ci95_pp[0]:+.2f}, {arm.delta_vs_strong_ci95_pp[1]:+.2f}] | "
                f"${arm.cost_per_successful_task:.2f} [${arm.cost_per_success_ci95[0]:.2f}, ${arm.cost_per_success_ci95[1]:.2f}] | "
                f"${arm.classifier_cost_usd:.4f} | "
                f"{arm.cost_reduction_vs_strong_pct:+.1f}% | "
                f"{arm.fallback_count} |"
            )
        lines.append("")
        lines.append(
            f"- **Adaptive Router Action Mix (`{scope.scope_name}`):** `{json.dumps(scope.arms['adaptive_router'].action_counts, sort_keys=True)}`"
        )
        lines.append("")
    return "\n".join(lines)


def evaluate_four_baselines(
    bundle_dir: Path,
    results_pq: Path,
    features_pq: Path,
    manifest_path: Path,
    split: str,
    shift_router_ref_dir: Path = Path("references/dsh-shift-router"),
    n_bootstrap: int = 500,
    seed: int = 42,
    *,
    pricing_path: Path = Path("data/pricing_table.json"),
    out_report_path: Path | None = None,
) -> BaselineComparisonReport:
    """Evaluate all 4 reference baselines + adaptive router on full & strict intersection subsets."""
    bdir = Path(bundle_dir)
    policy_raw = json.loads((bdir / "routing_policy.json").read_text(encoding="utf-8"))
    questions, _ = load_frozen_questions(bdir / "questions.json")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if split not in manifest.get("splits", {}):
        raise ValueError(f"Unknown split {split!r} in {manifest_path}")
    split_task_ids = sorted(str(t) for t in manifest["splits"][split])
    assert_no_split_leakage(split_task_ids, manifest_path, allowed_splits={split})

    pricing = (
        _load_pricing_table(pricing_path)
        if Path(pricing_path).is_file()
        else policy_raw["pricing_table"]
    )
    engine = PolicyEngine.from_bundle(bdir, pricing=pricing)

    ref_commit, judge_sha, shift_theta = _read_shift_router_reference(shift_router_ref_dir)

    all_mapped = _load_canonical_results(results_pq)
    split_df = all_mapped[all_mapped["task_id"].isin(split_task_ids)].copy()
    if split_df.empty:
        raise ValueError(f"No canonical benchmark rows found for split {split!r}")

    split_df, n_imputed, _ = impute_missing_costs(
        split_df,
        pricing,
        reference_medians=policy_raw.get("imputed_cost_medians_usd"),
    )

    piv_pass = split_df.pivot(
        index="task_id", columns="action_key_str", values="pass_rate"
    ).reindex(split_task_ids)
    piv_cost = split_df.pivot(
        index="task_id", columns="action_key_str", values="cost_usd"
    ).reindex(split_task_ids)
    piv_fail = split_df.pivot(
        index="task_id", columns="action_key_str", values="failure_type"
    ).reindex(split_task_ids)

    task_texts = (
        split_df.groupby("task_id")["task_text"].first().reindex(split_task_ids).to_dict()
    )
    task_groups = {
        tid: str(manifest["task_to_group"][tid]) for tid in split_task_ids
    }

    feat_df = pd.read_parquet(features_pq)
    feat_sub = feat_df[feat_df["task_id"].isin(split_task_ids)].set_index("task_id")
    probs_by_task: dict[str, dict[str, dict[str, float]]] = {}
    for tid in split_task_ids:
        row = feat_sub.loc[tid]
        probs_by_task[tid] = {
            q.id: {opt: float(row[feature_col_name(q.id, opt)]) for opt in q.options}
            for q in questions
        }

    strong_action_str = str(
        policy_raw.get("strong_anchor_action")
        or encode_action_key(("claude-opus-5-5", "max"))
    )
    flash_action_str = str(
        policy_raw.get("flash_anchor_action")
        or encode_action_key(("deepseek-flash", None))
    )
    strong_anchor_exec = _action_to_execution_action(decode_action_key(strong_action_str))

    active_action_keys = [decode_action_key(a) for a in policy_raw["active_actions"]]
    if decode_action_key(strong_action_str) not in active_action_keys:
        active_action_keys.append(decode_action_key(strong_action_str))
    candidate_actions = [_action_to_execution_action(k) for k in active_action_keys]

    strict_ids = sorted(piv_pass.dropna(axis=0, how="any").index.tolist())
    if not strict_ids:
        # Fallback to intersection of core actions if all-model intersection is empty
        core_cols = [c for c in (flash_action_str, strong_action_str) if c in piv_pass.columns]
        strict_ids = sorted(piv_pass[core_cols].dropna(axis=0, how="any").index.tolist())

    full_scope = _evaluate_scope(
        scope_name="full_split",
        task_ids=split_task_ids,
        piv_pass=piv_pass,
        piv_cost=piv_cost,
        piv_fail=piv_fail,
        task_texts=task_texts,
        task_groups=task_groups,
        probs_by_task=probs_by_task,
        engine=engine,
        candidate_actions=candidate_actions,
        strong_action_str=strong_action_str,
        flash_action_str=flash_action_str,
        strong_anchor_exec=strong_anchor_exec,
        shift_theta=shift_theta,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    strict_scope = _evaluate_scope(
        scope_name="strict_common_intersection",
        task_ids=strict_ids,
        piv_pass=piv_pass,
        piv_cost=piv_cost,
        piv_fail=piv_fail,
        task_texts=task_texts,
        task_groups=task_groups,
        probs_by_task=probs_by_task,
        engine=engine,
        candidate_actions=candidate_actions,
        strong_action_str=strong_action_str,
        flash_action_str=flash_action_str,
        strong_anchor_exec=strong_anchor_exec,
        shift_theta=shift_theta,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    report = BaselineComparisonReport(
        split=split,
        bundle_dir=bdir,
        bundle_sha256=str(policy_raw["bundle_sha256"]),
        winner_family=str(policy_raw["winner_family"]),
        shift_router_ref_commit=ref_commit,
        shift_router_judge_prompt_sha256=judge_sha,
        shift_router_theta=round(shift_theta, 6),
        missing_costs_imputed=n_imputed,
        adaptive_classifier_cost_total_usd=full_scope.arms["adaptive_router"].classifier_cost_usd,
        full_split=full_scope,
        strict_intersection=strict_scope,
        out_report_path=out_report_path,
    )

    if out_report_path is not None:
        out_md = Path(out_report_path)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_format_markdown_report(report), encoding="utf-8")
        out_json = out_md.with_suffix(".json")
        out_json.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Frozen policy bundle directory")
    parser.add_argument("--split", type=str, default="frozen_milestone_holdout")
    parser.add_argument("--out", type=Path, default=Path("data/processed/p3_baseline_report.md"))
    parser.add_argument("--results", type=Path, default=Path("data/processed/benchmark_results.parquet"))
    parser.add_argument("--features", type=Path, default=Path("data/processed/clef_features.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset_split_manifest.json"))
    parser.add_argument("--pricing", type=Path, default=Path("data/pricing_table.json"))
    parser.add_argument(
        "--shift-router-ref",
        type=Path,
        default=Path("references/dsh-shift-router"),
    )
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    report = evaluate_four_baselines(
        bundle_dir=args.bundle,
        results_pq=args.results,
        features_pq=args.features,
        manifest_path=args.manifest,
        split=args.split,
        shift_router_ref_dir=args.shift_router_ref,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        pricing_path=args.pricing,
        out_report_path=args.out,
    )
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
