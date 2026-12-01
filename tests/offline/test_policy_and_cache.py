from __future__ import annotations

import json
import math
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from control_plane.config_loader.loader import ExecutionAction
from control_plane.jev_client.client import QuestionSpec
from control_plane.policy_engine.cache_cost import (
    CacheControlConfig,
    CacheState,
    compute_switch_friction_usd,
    estimate_effective_cost,
)
from control_plane.policy_engine.engine import PolicyEngine, RouteDecision
from offline.ingest.pipeline import build_unified_dataset
from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl
from offline.policy.baselines import (
    BaselineComparisonReport,
    _heuristic_shift_router_verdict,
    decide_shift_router_tier,
    evaluate_four_baselines,
    parse_shift_router_judge_reply,
)
from offline.policy.trainer import TrainingReport, train_and_select_policy


def _mock_pricing() -> dict[str, dict[str, float]]:
    return {
        "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
        "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0, "cache_write": 6.25},
        "claude-sonnet-5-5": {"in": 2.4, "cached_in": 0.2, "out": 10.0, "cache_write": 3.0},
        "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0},
    }


def _actions() -> tuple[ExecutionAction, ExecutionAction, ExecutionAction, ExecutionAction, ExecutionAction]:
    strong_max = ExecutionAction(
        "claude-opus-5-5",
        "max",
        "https://sudocode.run",
        "t",
        "anthropic_message",
        None,
        "claude",
        "sudocode.run:anthropic_message",
    )
    strong_none = ExecutionAction(
        "claude-opus-5-5",
        "none",
        "https://sudocode.run",
        "t",
        "anthropic_message",
        None,
        "claude",
        "sudocode.run:anthropic_message",
    )
    sonnet_none = ExecutionAction(
        "claude-sonnet-5-5",
        "none",
        "https://sudocode.run",
        "t",
        "anthropic_message",
        None,
        "claude",
        "sudocode.run:anthropic_message",
    )
    sol = ExecutionAction(
        "gpt-6.2-sol",
        None,
        "https://sudocode.run",
        "t",
        "openai_completion",
        None,
        "gpt",
        "sudocode.run:openai_completion",
    )
    flash = ExecutionAction(
        "deepseek-flash",
        None,
        "https://api.deepseek.com/",
        "t",
        "openai_completion",
        393216,
        "deepseek",
        "api.deepseek.com:openai_completion",
    )
    return strong_max, strong_none, sonnet_none, sol, flash


def _build_synthetic_p3_fixtures(
    tmp_path: Path,
    *,
    n_tasks: int = 160,
    seed: int = 42,
) -> tuple[Path, Path, Path, list[QuestionSpec], Path, Path]:
    rng = np.random.default_rng(seed)
    norm_dir = tmp_path / "normalized"
    records: list[NormalizedBenchmarkRecord] = []
    sources = ("terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open")
    n_groups = 40

    tasks_meta: list[tuple[str, str, str]] = []
    for i in range(n_tasks):
        grp_idx = i % n_groups
        src = sources[grp_idx % len(sources)]
        gkey = f"{src}:fam-{grp_idx}"
        tid = f"p3-task-{i:03d}"
        tasks_meta.append((tid, src, gkey))

    # Latent signals driving q0 and q1
    z = rng.normal(0.0, 1.0, size=(n_tasks, 3))
    needs_strong = (1.5 * z[:, 0] + 1.2 * z[:, 1]) > 0.35
    needs_mid = (1.5 * z[:, 0] + 1.2 * z[:, 1]) > -0.45

    for i, (tid, src, gkey) in enumerate(tasks_meta):
        hard = bool(needs_strong[i])
        mid = bool(needs_mid[i])
        flash_pass = not mid
        sol_pass = not hard or bool(rng.random() < 0.72)
        opus_pass = True if (hard or mid) else bool(rng.random() < 0.90)
        sonnet_pass = bool(opus_pass and rng.random() < 0.85)

        # Intentionally make flash cost missing on terminal-bench-4.1 to verify conservative cost handling.
        flash_cost = None if src == "terminal-bench-4.1" else 0.35
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=(
                    f"Design architecture and investigate security trade-off in {tid}"
                    if hard
                    else f"Fix routine typo in README for {tid}"
                ),
                raw_model_id="raw_ds",
                harness="cli",
                trial_id="t1",
                passed=flash_pass,
                failure_type="value_correct" if flash_pass else ("timeout" if i % 7 == 0 else "other"),
                cost_usd=flash_cost,
                latency_sec=40.0,
            )
        )
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=f"Task {tid}",
                raw_model_id="raw_opus",
                harness="cli",
                thinking="max",
                trial_id="t1",
                passed=opus_pass,
                failure_type="value_correct" if opus_pass else "other",
                cost_usd=15.0,
                latency_sec=120.0,
            )
        )
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=f"Task {tid}",
                raw_model_id="raw_sonnet",
                harness="cli",
                thinking="max",
                trial_id="t1",
                passed=sonnet_pass,
                failure_type="value_correct" if sonnet_pass else "other",
                cost_usd=18.0,
                latency_sec=110.0,
            )
        )
        # Missing on maxxbench to test NaN matrix handling and strict common intersection.
        if src != "maxxbench":
            records.append(
                NormalizedBenchmarkRecord(
                    task_id=tid,
                    source_benchmark=src,
                    group_key=gkey,
                    task_text=f"Task {tid}",
                    raw_model_id="raw_sol",
                    harness="cli",
                    trial_id="t1",
                    passed=sol_pass,
                    failure_type="value_correct" if sol_pass else "other",
                    cost_usd=2.2,
                    latency_sec=65.0,
                )
            )

    for src in sources:
        src_recs = [r for r in records if r.source_benchmark == src]
        write_normalized_jsonl(src_recs, norm_dir / f"{src}.jsonl")

    pricing_path = tmp_path / "pricing_table.json"
    pricing_path.write_text(json.dumps(_mock_pricing()), encoding="utf-8")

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
                "raw_sonnet": {
                    "canonical_model_id": "claude-sonnet-5-5",
                    "thinking": "max",
                    "is_proxy": False,
                    "proxy_penalty_usd": 0.0,
                },
                "raw_sol": {
                    "canonical_model_id": "gpt-6.2-sol",
                    "thinking": None,
                    "is_proxy": True,
                    "proxy_penalty_usd": 0.005,
                },
            }
        ),
        encoding="utf-8",
    )

    res_pq = tmp_path / "benchmark_results.parquet"
    mf_path = tmp_path / "dataset_split_manifest.json"
    build_unified_dataset(norm_dir, pricing_path, mapping_path, res_pq, mf_path, seed=seed)

    questions = [
        QuestionSpec(id="q0", prompt="Requires architectural planning?", options=["yes", "no", "unclear"]),
        QuestionSpec(id="q1", prompt="Has strict edge constraints?", options=["yes", "no", "unclear"]),
        QuestionSpec(id="q2", prompt="Noise dimension?", options=["yes", "no", "unclear"]),
    ]

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    feat_data: dict[str, object] = {"task_id": [tid for tid, _, _ in tasks_meta]}
    for q_idx, q in enumerate(questions):
        if q_idx < 2:
            p_yes = np.clip(_sigmoid(2.0 * z[:, q_idx]) * 0.9 + 0.04, 0.02, 0.94)
        else:
            p_yes = rng.uniform(0.05, 0.90, size=n_tasks)
        p_unclear = rng.uniform(0.01, 0.04, size=n_tasks)
        p_no = np.clip(1.0 - p_yes - p_unclear, 0.01, 0.97)
        tot = p_yes + p_no + p_unclear
        feat_data[f"q__{q.id}__yes"] = (p_yes / tot).astype(float)
        feat_data[f"q__{q.id}__no"] = (p_no / tot).astype(float)
        feat_data[f"q__{q.id}__unclear"] = (p_unclear / tot).astype(float)

    feat_pq = tmp_path / "clef_features.parquet"
    pd.DataFrame(feat_data).to_parquet(feat_pq, index=False)
    return res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path


def test_warm_cache_downgrade_suppression_and_hysteresis_prevent_thrashing():
    strong_max, strong, sonnet, _, flash = _actions()
    state = CacheState(
        sticky_model="claude-opus-5-5",
        sticky_thinking="none",
        sticky_model_family="claude",
        sticky_endpoint_family=strong.endpoint_family,
        prefix_tokens=24000,
        expected_new_tokens=500,
        seconds_since_last_turn=30.0,
    )
    # Same-gateway sonnet MUST NOT be marked warm.
    assert estimate_effective_cost(sonnet, state, _mock_pricing(), CacheControlConfig())[1] is False

    engine = PolicyEngine.from_mock_scores(
        {("claude-opus-5-5", "none"): 0.99, ("deepseek-flash", None): 0.96},
        cache_cfg=CacheControlConfig(),
    )
    decision = engine.choose(
        {"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [strong_max, strong, flash],
        state,
        strong_anchor=strong_max,
    )
    assert isinstance(decision, RouteDecision)
    assert decision.selected_model == "claude-opus-5-5"
    assert decision.cache_suppressed_downgrade is True
    assert decision.cache_break is False
    assert any(
        entry["model_id"] == strong_max.model_id and entry["thinking"] == strong_max.thinking
        for entry in decision.fallback_chain
    )

    # Case A: prefix_tokens > 16000 with rebound_prob=0 and flash exec_loss ~8.0% lower
    # than warm strong (best_key != sticky_key) -> MUST hit warm_cache_downgrade_suppressed & cache_break=False.
    # strong warm: (24000*0.5 + 500*5.0 + 1000*20.0)/1e6 + 0.01*0.05 = 0.0345 + 0.0005 = 0.0350
    # flash cold:  (24500*1.1 + 1000*3.75)/1e6 + 0.001 (friction) + 0.0005 (fail) = 0.03070 + 0.0015 = 0.03220 (-8.0%, abs=0.0028 >= 0.002)
    low_rebound_cfg = CacheControlConfig(
        downgrade_suppress_tokens=16000,
        hysteresis_rel_margin=0.15,
        hysteresis_abs_usd=0.002,
        rebound_prob=0.0,
        base_switch_friction_usd=0.0005,
    )
    suppression_pricing = {
        "claude-opus-5-5": {"in": 5.0, "cached_in": 0.5, "out": 20.0, "cache_write": 6.25},
        "deepseek-flash": {"in": 1.1, "cached_in": 0.1, "out": 3.75, "cache_write": 1.1},
    }
    engine_suppressed = PolicyEngine.from_mock_scores(
        {("claude-opus-5-5", "none"): 0.99, ("deepseek-flash", None): 0.99},
        cache_cfg=low_rebound_cfg,
        pricing=suppression_pricing,
        rework_cost_usd=0.05,
    )
    held_decision = engine_suppressed.choose(
        {"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [strong_max, strong, flash],
        state,
        strong_anchor=strong_max,
    )
    assert held_decision.selected_model == "claude-opus-5-5"
    assert held_decision.decision_reason == "warm_cache_downgrade_suppressed"
    assert held_decision.cache_suppressed_downgrade is True
    assert held_decision.cache_break is False

    # Case B: prefix_tokens <= 16000 (8K) with flash exec_loss ~10.2% lower (<15% rel margin)
    # -> MUST hit hysteresis_guard_hold & cache_break=False.
    # strong warm: (8000*0.5 + 500*5.0 + 1000*20.0)/1e6 + 0.0005 = 0.0270
    # flash cold:  (8500*1.5 + 1000*10.0)/1e6 + 0.001 + 0.0005 = 0.02425 (-10.19%, abs=0.00275 >= 0.002)
    short_warm_state = CacheState(
        sticky_model="claude-opus-5-5",
        sticky_thinking="none",
        sticky_model_family="claude",
        sticky_endpoint_family=strong.endpoint_family,
        prefix_tokens=8000,
        expected_new_tokens=500,
        seconds_since_last_turn=30.0,
    )
    engine_hyst_rel = PolicyEngine.from_mock_scores(
        {("claude-opus-5-5", "none"): 0.99, ("deepseek-flash", None): 0.99},
        cache_cfg=low_rebound_cfg,
        pricing={
            "claude-opus-5-5": {"in": 5.0, "cached_in": 0.5, "out": 20.0, "cache_write": 6.25},
            "deepseek-flash": {"in": 1.5, "cached_in": 0.1, "out": 10.0, "cache_write": 1.5},
        },
        rework_cost_usd=0.05,
    )
    hyst_rel_dec = engine_hyst_rel.choose(
        {"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [strong_max, strong, flash],
        short_warm_state,
        strong_anchor=strong_max,
    )
    assert hyst_rel_dec.selected_model == "claude-opus-5-5"
    assert hyst_rel_dec.decision_reason == "hysteresis_guard_hold"
    assert hyst_rel_dec.cache_suppressed_downgrade is True
    assert hyst_rel_dec.cache_break is False

    # Case C: rel_savings >= 15% (~18.75%) BUT abs_savings < $0.002 ($0.0015) -> hysteresis_guard_hold.
    tiny_abs_state = CacheState(
        sticky_model="claude-opus-5-5",
        sticky_thinking="none",
        sticky_model_family="claude",
        sticky_endpoint_family=strong.endpoint_family,
        prefix_tokens=1000,
        expected_new_tokens=500,
        seconds_since_last_turn=30.0,
    )
    engine_hyst_abs = PolicyEngine.from_mock_scores(
        {("claude-opus-5-5", "none"): 0.99, ("deepseek-flash", None): 0.99},
        cache_cfg=low_rebound_cfg,
        pricing={
            "claude-opus-5-5": {"in": 1.0, "cached_in": 0.5, "out": 6.5, "cache_write": 1.25},
            "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 4.775, "cache_write": 0.15},
        },
        rework_cost_usd=0.05,
    )
    hyst_abs_dec = engine_hyst_abs.choose(
        {"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [strong_max, strong, flash],
        tiny_abs_state,
        strong_anchor=strong_max,
    )
    assert hyst_abs_dec.selected_model == "claude-opus-5-5"
    assert hyst_abs_dec.decision_reason == "hysteresis_guard_hold"
    assert hyst_abs_dec.cache_suppressed_downgrade is True
    assert hyst_abs_dec.cache_break is False

    # Case D: >16K warm cache with huge price gap (cost_override=True and passes_hysteresis=True)
    # -> MUST release downgrade to flash and mark cache_break=True.
    engine_release = PolicyEngine.from_mock_scores(
        {("claude-opus-5-5", "none"): 0.99, ("deepseek-flash", None): 0.99},
        cache_cfg=low_rebound_cfg,
        pricing={
            "claude-opus-5-5": {"in": 5.0, "cached_in": 0.5, "out": 20.0, "cache_write": 6.25},
            "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
        },
        rework_cost_usd=0.05,
    )
    release_dec = engine_release.choose(
        {"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [strong_max, strong, flash],
        state,
        strong_anchor=strong_max,
    )
    assert release_dec.selected_model == "deepseek-flash"
    assert release_dec.decision_reason == "min_expected_loss"
    assert release_dec.cache_suppressed_downgrade is False
    assert release_dec.cache_break is True

    # Once cache expires (> TTL 300s), downgrade to flash is allowed.
    cold_state = CacheState(
        sticky_model="claude-opus-5-5",
        sticky_thinking="none",
        sticky_model_family="claude",
        sticky_endpoint_family=strong.endpoint_family,
        prefix_tokens=24000,
        expected_new_tokens=500,
        seconds_since_last_turn=350.0,
    )
    cold_decision = engine.choose(
        {"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [strong_max, strong, flash],
        cold_state,
        strong_anchor=strong_max,
    )
    assert cold_decision.selected_model == "deepseek-flash"
    assert cold_decision.cache_suppressed_downgrade is False
    assert cold_decision.cache_break is False


def test_thinking_switch_breaks_cache_and_switching_friction_scales():
    strong_max, strong_none, sonnet_none, _, flash = _actions()
    pricing = _mock_pricing()
    state = CacheState(
        sticky_model="claude-opus-5-5",
        sticky_thinking="none",
        sticky_model_family="claude",
        sticky_endpoint_family=strong_none.endpoint_family,
        prefix_tokens=8000,
        expected_new_tokens=400,
        seconds_since_last_turn=20.0,
    )

    cfg_breaks = CacheControlConfig(thinking_switch_breaks_cache=True)
    cfg_keeps = CacheControlConfig(thinking_switch_breaks_cache=False)

    assert estimate_effective_cost(strong_none, state, pricing, cfg_breaks)[1] is True
    assert estimate_effective_cost(strong_max, state, pricing, cfg_breaks)[1] is False
    assert estimate_effective_cost(strong_max, state, pricing, cfg_keeps)[1] is True
    assert estimate_effective_cost(sonnet_none, state, pricing, cfg_keeps)[1] is False

    same_fam_friction = compute_switch_friction_usd(sonnet_none, state, cfg_breaks)
    cross_ep_friction = compute_switch_friction_usd(flash, state, cfg_breaks)
    assert cross_ep_friction > same_fam_friction > 0.0


def test_thinking_switch_breaks_cache_false_holds_exact_sticky_thinking():
    strong_max, strong_none, _, _, flash = _actions()
    cfg_keeps = CacheControlConfig(thinking_switch_breaks_cache=False)
    state = CacheState(
        sticky_model="claude-opus-5-5",
        sticky_thinking="none",
        sticky_model_family="claude",
        sticky_endpoint_family=strong_none.endpoint_family,
        prefix_tokens=8000,
        expected_new_tokens=400,
        seconds_since_last_turn=20.0,
    )
    engine = PolicyEngine.from_mock_scores(
        {
            ("claude-opus-5-5", "none"): 0.98,
            ("claude-opus-5-5", "max"): 0.98,
            ("deepseek-flash", None): 0.80,
        },
        cache_cfg=cfg_keeps,
    )
    probs = {"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}}

    # Regardless of candidate ordering, exact ("claude-opus-5-5", "none") MUST be held via hysteresis.
    for candidates in ([strong_none, strong_max, flash], [strong_max, strong_none, flash]):
        dec = engine.choose(probs, candidates, state, strong_anchor=strong_max)
        assert dec.selected_model == "claude-opus-5-5"
        assert dec.thinking == "none"
        assert dec.decision_reason == "hysteresis_guard_hold"
        assert dec.cache_break is False

    # Fallback to another warm thinking mode on same model if exact tuple is absent.
    dec_fb = engine.choose(probs, [strong_max, flash], state, strong_anchor=strong_max)
    assert dec_fb.selected_model == "claude-opus-5-5"
    assert dec_fb.thinking == "max"
    assert dec_fb.cache_break is False


def test_critical_unclear_fail_closed_and_no_candidates_fallback():
    strong_max, strong_none, _, _, flash = _actions()
    engine = PolicyEngine.from_mock_scores(
        {("claude-opus-5-5", "none"): 0.98, ("deepseek-flash", None): 0.97},
        cache_cfg=CacheControlConfig(critical_unclear_threshold=0.50),
        critical_question_ids=["q0"],
    )
    cold_state = CacheState(prefix_tokens=500, expected_new_tokens=200, seconds_since_last_turn=999.0)

    # Critical question argmax == unclear -> fail-closed to strong_anchor.
    dec_argmax = engine.choose(
        {"q0": {"yes": 0.30, "no": 0.25, "unclear": 0.45}},
        [strong_max, strong_none, flash],
        cold_state,
        strong_anchor=strong_max,
    )
    assert dec_argmax.selected_model == strong_max.model_id
    assert dec_argmax.thinking == strong_max.thinking
    assert dec_argmax.decision_reason == "fail_closed_unclear"

    # Critical question unclear >= threshold (0.50) even if tied -> fail-closed.
    dec_thresh = engine.choose(
        {"q0": {"yes": 0.50, "no": 0.0, "unclear": 0.50}},
        [strong_max, strong_none, flash],
        cold_state,
        strong_anchor=strong_max,
    )
    assert dec_thresh.selected_model == strong_max.model_id
    assert dec_thresh.decision_reason == "fail_closed_unclear"

    # Non-critical unclear does not fail-close.
    dec_non_crit = engine.choose(
        {
            "q0": {"yes": 0.1, "no": 0.85, "unclear": 0.05},
            "q1": {"yes": 0.1, "no": 0.1, "unclear": 0.8},
        },
        [strong_max, strong_none, flash],
        cold_state,
        strong_anchor=strong_max,
    )
    assert dec_non_crit.decision_reason != "fail_closed_unclear"

    # Disjoint candidate set -> fail_closed_no_candidates.
    unknown = ExecutionAction(
        "kimi-3.1", None, "https://gw.example", "t", "openai_completion", None, "kimi", "gw.example:openai_completion"
    )
    dec_empty = engine.choose(
        {"q0": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [unknown],
        cold_state,
        strong_anchor=strong_max,
    )
    assert dec_empty.selected_model == strong_max.model_id
    assert dec_empty.decision_reason == "fail_closed_no_candidates"

    # Explicit alias table maps legacy/raw model identifier to policy-supported action.
    alias_engine = PolicyEngine(
        supported_actions=[("deepseek-flash", None), ("claude-opus-5-5", "max")],
        cache_cfg=CacheControlConfig(),
        pricing=_mock_pricing(),
        critical_question_ids=["q0"],
        alias_table={"raw_ds": ("deepseek-flash", None)},
        mock_scores={("deepseek-flash", None): 0.98, ("claude-opus-5-5", "max"): 0.99},
    )
    aliased_flash = ExecutionAction(
        "raw_ds", None, "https://api.deepseek.com/", "t", "openai_completion", None, "deepseek", "api.deepseek.com:openai_completion"
    )
    dec_alias = alias_engine.choose(
        {"q0": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
        [aliased_flash, strong_max],
        cold_state,
        strong_anchor=strong_max,
    )
    assert dec_alias.selected_model == "raw_ds"
    assert dec_alias.decision_reason == "min_expected_loss"


@pytest.mark.parametrize(
    "bad_probs",
    [
        {"q0": {"yes": 0.1, "no": 0.1, "unclear": float("nan")}, "q1": {"yes": 0.2, "no": 0.7, "unclear": 0.1}, "q2": {"yes": 0.2, "no": 0.7, "unclear": 0.1}},
        {"q0": {"yes": float("inf"), "no": 0.1, "unclear": 0.1}, "q1": {"yes": 0.2, "no": 0.7, "unclear": 0.1}, "q2": {"yes": 0.2, "no": 0.7, "unclear": 0.1}},
        {"q0": {"yes": 0.1, "no": 0.8, "unclear": 0.1}, "q1": {"yes": 0.2, "no": float("-inf"), "unclear": 0.1}, "q2": {"yes": 0.2, "no": 0.7, "unclear": 0.1}},
        {"q0": {"yes": 0.1, "no": 0.8, "unclear": 0.1}, "q1": {"yes": 0.2, "no": 0.7, "unclear": 1.2}, "q2": {"yes": 0.2, "no": 0.7, "unclear": 0.1}},
        {"q0": {"yes": 0.1, "no": 0.8, "unclear": 0.1}, "q1": {"yes": True, "no": 0.7, "unclear": 0.1}, "q2": {"yes": 0.2, "no": 0.7, "unclear": 0.1}},
    ],
)
def test_non_finite_and_invalid_probs_fail_closed_without_crashing(tmp_path: Path, bad_probs: dict):
    strong_max, strong_none, sonnet_none, sol, flash = _actions()
    cold_state = CacheState(prefix_tokens=500, expected_new_tokens=200, seconds_since_last_turn=999.0)

    mock_engine = PolicyEngine.from_mock_scores(
        {("claude-opus-5-5", "none"): 0.98, ("deepseek-flash", None): 0.97},
        critical_question_ids=["q0"],
    )
    mock_dec = mock_engine.choose(bad_probs, [strong_max, strong_none, flash], cold_state, strong_anchor=strong_max)
    assert mock_dec.selected_model == strong_max.model_id
    assert mock_dec.thinking == strong_max.thinking
    assert mock_dec.decision_reason == "fail_closed_invalid_probs"

    res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path = _build_synthetic_p3_fixtures(tmp_path)
    bundle_dir = tmp_path / "bundle_nan"
    train_and_select_policy(res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path, bundle_dir, seed=42)
    bundle_engine = PolicyEngine.from_bundle(bundle_dir, pricing=_mock_pricing())
    bundle_dec = bundle_engine.choose(
        bad_probs, [strong_max, strong_none, sonnet_none, sol, flash], cold_state, strong_anchor=strong_max
    )
    assert bundle_dec.selected_model == strong_max.model_id
    assert bundle_dec.thinking == strong_max.thinking
    assert bundle_dec.decision_reason == "fail_closed_invalid_probs"


def test_trainer_reproduces_frozen_policy_deterministically_and_enforces_cv_train_only(tmp_path: Path):
    res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path = _build_synthetic_p3_fixtures(tmp_path)

    r1 = train_and_select_policy(
        res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path, tmp_path / "b1", seed=42
    )
    r2 = train_and_select_policy(
        res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path, tmp_path / "b2", seed=42
    )
    assert isinstance(r1, TrainingReport)
    assert r1.bundle_sha256 == r2.bundle_sha256
    assert r1.winner_family in {"sparse_tree_1_2", "shallow_tree_d4", "cross_source_knn_12", "l2_logreg"}
    assert set(r1.family_candidates_evaluated) == {
        "sparse_tree_1_2",
        "shallow_tree_d4",
        "cross_source_knn_12",
        "l2_logreg",
    }
    assert r1.missing_costs_imputed > 0

    # Poison auto_gate_val and frozen_milestone_holdout; bundle hash MUST remain unchanged (0 leakage).
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    poisoned_res_df = pd.read_parquet(res_pq)
    non_train = set(mf["splits"]["auto_gate_val"]) | set(mf["splits"]["frozen_milestone_holdout"])
    poisoned_res_df.loc[poisoned_res_df["task_id"].isin(non_train), "pass_rate"] = 0.0
    poisoned_res_df.loc[poisoned_res_df["task_id"].isin(non_train), "cost_usd"] = 9999.0
    poisoned_res_pq = tmp_path / "poisoned_res.parquet"
    poisoned_res_df.to_parquet(poisoned_res_pq, index=False)

    poisoned_feat_df = pd.read_parquet(feat_pq)
    poisoned_feat_df.loc[poisoned_feat_df["task_id"].isin(non_train), "q__q0__yes"] = np.nan
    poisoned_feat_pq = tmp_path / "poisoned_feat.parquet"
    poisoned_feat_df.to_parquet(poisoned_feat_pq, index=False)

    r3 = train_and_select_policy(
        poisoned_res_pq,
        poisoned_feat_pq,
        mf_path,
        questions,
        pricing_path,
        mapping_path,
        tmp_path / "b3",
        seed=42,
    )
    assert r3.bundle_sha256 == r1.bundle_sha256

    # Bundle loading, checksum verification, and fast local inference (<5ms).
    engine = PolicyEngine.from_bundle(tmp_path / "b1", pricing=_mock_pricing())
    assert engine.bundle_sha256 == r1.bundle_sha256
    strong_max, strong_none, sonnet_none, sol, flash = _actions()
    cold_state = CacheState(prefix_tokens=1000, expected_new_tokens=300, seconds_since_last_turn=999.0)
    probs = {
        q.id: {"yes": 0.1, "no": 0.85, "unclear": 0.05}
        for q in questions
    }
    t0 = time.perf_counter()
    for _ in range(20):
        dec = engine.choose(probs, [strong_max, strong_none, sonnet_none, sol, flash], cold_state, strong_anchor=strong_max)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert avg_ms < 5.0
    assert isinstance(dec, RouteDecision)

    # Tampered bundle file fails checksum verification.
    tampered_dir = tmp_path / "b1_tampered"
    tampered_dir.mkdir()
    for item in (tmp_path / "b1").iterdir():
        (tampered_dir / item.name).write_bytes(item.read_bytes())
    policy_json = json.loads((tampered_dir / "routing_policy.json").read_text(encoding="utf-8"))
    policy_json["classifier_cost_usd"] = 999.0
    (tampered_dir / "routing_policy.json").write_text(json.dumps(policy_json), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum|sha256"):
        PolicyEngine.from_bundle(tampered_dir, pricing=_mock_pricing())

    # Dual SHA-256 check: missing or mismatched bundle_sha256 in either file must reject.
    for missing_file in ("routing_policy.json", "manifest.json"):
        bad_dir = tmp_path / f"b1_missing_{missing_file}"
        bad_dir.mkdir()
        for item in (tmp_path / "b1").iterdir():
            (bad_dir / item.name).write_bytes(item.read_bytes())
        doc = json.loads((bad_dir / missing_file).read_text(encoding="utf-8"))
        doc["bundle_sha256"] = ""
        (bad_dir / missing_file).write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match="bundle_sha256"):
            PolicyEngine.from_bundle(bad_dir, pricing=_mock_pricing())

    mismatch_dir = tmp_path / "b1_mismatch_sha"
    mismatch_dir.mkdir()
    for item in (tmp_path / "b1").iterdir():
        (mismatch_dir / item.name).write_bytes(item.read_bytes())
    mf_doc = json.loads((mismatch_dir / "manifest.json").read_text(encoding="utf-8"))
    mf_doc["bundle_sha256"] = "0" * 64
    (mismatch_dir / "manifest.json").write_text(json.dumps(mf_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        PolicyEngine.from_bundle(mismatch_dir, pricing=_mock_pricing())


def test_baselines_evaluate_four_arms_bootstrap_ci_and_strict_intersection(tmp_path: Path):
    res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path = _build_synthetic_p3_fixtures(tmp_path)
    bundle_dir = tmp_path / "bundle"
    train_and_select_policy(res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path, bundle_dir, seed=42)

    q_path = bundle_dir / "questions.json"
    assert q_path.is_file()

    # Point to repo's references/dsh-shift-router if present, else synthesize minimal fixture.
    real_ref = Path("/Sites/dsh-addoil/dsh-smartsaver/references/dsh-shift-router")
    if real_ref.is_dir():
        ref_dir = real_ref
    else:
        ref_dir = tmp_path / "ref_shift"
        (ref_dir / "src").mkdir(parents=True)
        (ref_dir / "src" / "judge.ts").write_text('export const JUDGE_PROMPT = "architecture security design";', encoding="utf-8")
        (ref_dir / "src" / "router.ts").write_text("export const reworkPenalty = 3;", encoding="utf-8")

    out_md = tmp_path / "baseline_report.md"
    report = evaluate_four_baselines(
        bundle_dir,
        res_pq,
        feat_pq,
        mf_path,
        split="frozen_milestone_holdout",
        shift_router_ref_dir=ref_dir,
        pricing_path=pricing_path,
        n_bootstrap=500,
        seed=42,
        out_report_path=out_md,
    )
    assert isinstance(report, BaselineComparisonReport)
    expected_arms = {
        "all_flash",
        "all_strong_anchor",
        "failure_escalation_single_hop",
        "failure_escalation_oracle_upper_bound",
        "original_dsh_shift_router",
        "adaptive_router",
    }
    assert expected_arms.issubset(set(report.full_split.arms.keys()))
    assert expected_arms.issubset(set(report.strict_intersection.arms.keys()))
    assert report.full_split.n_tasks > report.strict_intersection.n_tasks > 0
    assert report.adaptive_classifier_cost_total_usd > 0.0
    assert report.full_split.arms["adaptive_router"].classifier_cost_usd > 0.0
    assert report.full_split.arms["all_flash"].classifier_cost_usd == 0.0

    # Verify Bootstrap 95% CI bounds are ordered and valid.
    for arm in report.full_split.arms.values():
        assert arm.pass_rate_ci95[0] <= arm.pass_rate <= arm.pass_rate_ci95[1]
        assert arm.cost_per_success_ci95[0] <= arm.cost_per_success_ci95[1]
        assert arm.mean_cost_usd > 0.0  # missing costs must never be imputed as $0.00

    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "strict" in md_text.lower() or "intersection" in md_text.lower()
    assert report.shift_router_ref_commit


def test_tree_cv_fits_per_subset_targets_and_safety_margin_prefers_safe_cv_model(tmp_path: Path):
    res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path = _build_synthetic_p3_fixtures(tmp_path)

    # 1. Verify Finding 4: joint tree CV fits strictly on each subset's Y_sub columns (excluding sonnet).
    r_sub_base = train_and_select_policy(
        res_pq,
        feat_pq,
        mf_path,
        questions,
        pricing_path,
        mapping_path,
        tmp_path / "b_sub_base",
        seed=42,
        max_cv_drop_pp=1.0,
        allowed_families=("sparse_tree_1_2", "shallow_tree_d4"),
        allowed_subsets=("core_anchors",),
    )

    altered_df = pd.read_parquet(res_pq)
    feat_df = pd.read_parquet(feat_pq).set_index("task_id")
    sonnet_mask = altered_df["canonical_model_id"] == "claude-sonnet-5-5"
    for idx in altered_df.index[sonnet_mask]:
        tid = str(altered_df.at[idx, "task_id"])
        altered_df.at[idx, "pass_rate"] = 1.0 if float(feat_df.at[tid, "q__q2__yes"]) > 0.5 else 0.0
    altered_res_pq = tmp_path / "altered_sonnet.parquet"
    altered_df.to_parquet(altered_res_pq, index=False)

    r_sub_altered = train_and_select_policy(
        altered_res_pq,
        feat_pq,
        mf_path,
        questions,
        pricing_path,
        mapping_path,
        tmp_path / "b_sub_altered",
        seed=42,
        max_cv_drop_pp=1.0,
        allowed_families=("sparse_tree_1_2", "shallow_tree_d4"),
        allowed_subsets=("core_anchors",),
    )
    assert r_sub_altered.bundle_sha256 == r_sub_base.bundle_sha256
    assert r_sub_altered.best_per_family == r_sub_base.best_per_family
    assert r_sub_altered.critical_question_ids == r_sub_base.critical_question_ids

    # 2. Verify Finding 5: full 4-family training enforces max_cv_drop_pp=1.0 safety margin first.
    r_full = train_and_select_policy(
        res_pq,
        feat_pq,
        mf_path,
        questions,
        pricing_path,
        mapping_path,
        tmp_path / "b_full",
        seed=42,
        max_cv_drop_pp=1.0,
    )
    policy_raw = json.loads((tmp_path / "b_full" / "routing_policy.json").read_text(encoding="utf-8"))
    assert policy_raw["cv_summary"]["max_cv_drop_pp"] == 1.0
    any_safe = any(ev.feasible_within_safety_margin for ev in r_full.best_per_family.values())
    if any_safe:
        assert r_full.best_per_family[r_full.winner_family].feasible_within_safety_margin is True
        assert r_full.winner_cv_pass_rate >= r_full.strong_anchor_cv_pass_rate - 0.01 - 1e-9


def test_shift_router_real_judge_runner_non_tautology_and_usage_cost(tmp_path: Path):
    # 1. Verify tautology removal: low confidence (< 0.5) holds on fast regardless of tier.
    assert decide_shift_router_tier({"tier": "smart", "confidence": 0.35, "source": "llm"}, 1.0 / 3.0) is False
    assert decide_shift_router_tier({"tier": "smart", "confidence": 0.85, "source": "llm"}, 1.0 / 3.0) is True
    assert decide_shift_router_tier({"tier": "fast", "confidence": 0.80, "source": "llm"}, 1.0 / 3.0) is False
    assert decide_shift_router_tier({"tier": "smart", "confidence": 0.90, "source": "fallback"}, 1.0 / 3.0) is False

    ambiguous_fb = _heuristic_shift_router_verdict("Update helper module for data processing task")
    assert ambiguous_fb["confidence"] < 0.5
    assert decide_shift_router_tier(ambiguous_fb, 1.0 / 3.0) is False

    # 2. Verify reasoning_content + fenced JSON reply parser matching judge.ts
    parsed = parse_shift_router_judge_reply(
        '```json\n{"tier": "smart", "confidence": 0.88, "reason": "architecture design", "orchestrate": true}\n```'
    )
    assert parsed is not None
    assert parsed["tier"] == "smart"
    assert parsed["confidence"] == 0.88
    assert parsed["orchestrate"] is True

    # 3. Verify live JUDGE_PROMPT HTTP runner + cache + exact usage cost via MockTransport.
    res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path = _build_synthetic_p3_fixtures(tmp_path)
    bundle_dir = tmp_path / "bundle_sr"
    train_and_select_policy(res_pq, feat_pq, mf_path, questions, pricing_path, mapping_path, bundle_dir, seed=42)

    cfg_yaml = tmp_path / "config.yaml"
    cfg_yaml.write_text(
        "- llm_model: deepseek-flash\n"
        "  llm_base_url: https://mock.deepseek.test/\n"
        "  llm_auth_token: test-token-value\n"
        "  llm_type: openai_completion\n"
        "  max_output_tokens: 393216\n",
        encoding="utf-8",
    )

    real_ref = Path("/Sites/dsh-addoil/dsh-smartsaver/references/dsh-shift-router")
    ref_dir = real_ref if real_ref.is_dir() else tmp_path / "ref_shift"
    if not real_ref.is_dir():
        (ref_dir / "src").mkdir(parents=True)
        (ref_dir / "src" / "judge.ts").write_text('export const JUDGE_PROMPT = `System Judge`;', encoding="utf-8")
        (ref_dir / "src" / "router.ts").write_text("export const reworkPenalty = 3;", encoding="utf-8")

    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        payload = json.loads(request.content.decode("utf-8"))
        user_msg = payload["messages"][1]["content"]
        is_arch = "architecture" in user_msg.lower()
        verdict = {"tier": "smart" if is_arch else "fast", "confidence": 0.90, "reason": "test", "orchestrate": False}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(verdict), "reasoning_content": "thinking..."}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_cache_hit_tokens": 500},
            },
        )

    cache_path = tmp_path / "shift_judge_cache.json"
    rep_live = evaluate_four_baselines(
        bundle_dir,
        res_pq,
        feat_pq,
        mf_path,
        split="frozen_milestone_holdout",
        shift_router_ref_dir=ref_dir,
        pricing_path=pricing_path,
        n_bootstrap=100,
        seed=42,
        judge_cache_path=cache_path,
        config_yaml_path=cfg_yaml,
        run_live_judge=True,
        judge_transport=httpx.MockTransport(_handler),
    )
    assert rep_live.shift_router_judge_mode == "live_llm_judge"
    assert cache_path.is_file()
    assert call_count == rep_live.full_split.n_tasks
    # Exact DeepSeek usage cost per call: (500*0.15 + 500*0.003 + 200*0.6) / 1e6 = 0.0001965
    expected_total_clf = round(rep_live.full_split.n_tasks * 0.0001965, 6)
    assert math.isclose(rep_live.full_split.arms["original_dsh_shift_router"].classifier_cost_usd, expected_total_clf, rel_tol=1e-4)

    # Re-running with same cache must hit cache with 0 extra HTTP requests.
    prev_calls = call_count
    rep_cached = evaluate_four_baselines(
        bundle_dir,
        res_pq,
        feat_pq,
        mf_path,
        split="frozen_milestone_holdout",
        shift_router_ref_dir=ref_dir,
        pricing_path=pricing_path,
        n_bootstrap=100,
        seed=42,
        judge_cache_path=cache_path,
        config_yaml_path=cfg_yaml,
        run_live_judge=True,
        judge_transport=httpx.MockTransport(_handler),
    )
    assert rep_cached.shift_router_judge_mode == "live_llm_judge_cached"
    assert call_count == prev_calls


def test_default_thinking_switch_breaks_cache_is_false_and_v1_bundle_integrity():
    cfg_default = CacheControlConfig()
    assert cfg_default.thinking_switch_breaks_cache is False

    strong_max, strong_none, _, _, _ = _actions()
    state = CacheState(
        sticky_model="claude-opus-5-5",
        sticky_thinking="max",
        sticky_model_family="claude",
        sticky_endpoint_family=strong_max.endpoint_family,
        prefix_tokens=8000,
        expected_new_tokens=400,
        seconds_since_last_turn=20.0,
    )
    assert estimate_effective_cost(strong_none, state, _mock_pricing(), cfg_default)[1] is True

    real_v1 = Path("/Sites/dsh-addoil/dsh-smartsaver/data/registry/v1")
    if real_v1.is_dir():
        override_engine = PolicyEngine.from_bundle(
            real_v1,
            cache_cfg=CacheControlConfig(thinking_switch_breaks_cache=False),
        )
        assert override_engine.cache_cfg.thinking_switch_breaks_cache is False
        assert (
            override_engine.bundle_sha256
            == "ca4acb26a65d636a34dd547279403f2570d4ddb57e58541cec654eaba0b8a413"
        )

