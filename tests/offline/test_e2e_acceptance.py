from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from control_plane.api.schemas import RouteRequest, RouteResponse
from control_plane.config_loader.loader import ConfigError, ExecutionAction
from control_plane.jev_client.client import QuestionSpec
from control_plane.jev_client.questions import compute_questions_sha256
from control_plane.policy_engine.engine import PolicyEngine, compute_bundle_sha256
from offline.replay import AcceptanceSummary as ExportedSummary
from offline.replay import run_v1_acceptance_drill as exported_drill
from offline.replay._dry_run_fixtures import (
    DEFAULT_CONFIG_YAML,
    DEFAULT_PRICING,
    DryRunJevClient,
    PrefixStatefulMockLLM,
    build_dry_run_fixtures,
)
from offline.replay.acceptance_runner import (
    AcceptanceSummary,
    _ASGISidecarAdapter,
    _clone_bundle,
    _collect_route_telemetry,
    _evaluate_clef_compliance,
    _evaluate_redlines,
    _load_or_mock_config,
    run_v1_acceptance_drill,
)
from offline.replay.harness import ArmMetrics, ReplayReport


def test_v1_acceptance_drill_verifies_promotion_rollback_and_targets(tmp_path: Path) -> None:
    out_md = tmp_path / "v1_acceptance.md"
    summary = run_v1_acceptance_drill(
        tmp_path,
        out_markdown=out_md,
        dry_run_fixtures=True,
    )

    assert isinstance(summary, AcceptanceSummary)
    assert summary.replay_mode == "dry_run_fixture"
    assert summary.positive_cycle_promoted is True
    assert summary.fault_injection_rolled_back is True
    assert summary.blocked_faulty_version is True
    assert summary.accuracy_drop_pp <= 3.0
    assert summary.cost_reduction_pct >= 30.0
    assert summary.strict_intersection_accuracy_drop_pp <= 3.0
    assert summary.strict_intersection_cost_reduction_pct >= 30.0
    assert summary.replay_all_repeats_pass_rate >= 0.9
    assert summary.replay_cache_hit_ratio > 0.0
    assert summary.replay_classifier_cost_usd > 0.0
    assert summary.replay_median_e2e_latency_ms > 0.0
    assert summary.all_targets_met is True
    assert summary.report_markdown_path == str(out_md)
    assert out_md.is_file()


def test_acceptance_drill_enforces_anti_leakage_anti_flapping_and_sha_blacklist(
    tmp_path: Path,
) -> None:
    out_md = tmp_path / "reports" / "v1_acceptance.md"
    summary = run_v1_acceptance_drill(
        tmp_path,
        out_markdown=out_md,
        dry_run_fixtures=True,
        replay_repeats=2,
    )

    ev = summary.evidence
    pos = ev["positive_cycle"]
    assert pos["misroute_packet"]["total_sidecar_events"] >= 50
    assert pos["misroute_packet"]["meets_min_threshold"] is True
    assert pos["misroute_packet"]["misroute_count"] > 0
    assert pos["holdout_leakage_blocked"] is True
    assert "leakage" in pos["holdout_leakage_error"].lower()
    assert pos["gate"]["eval_split"] == "auto_gate_val"
    assert pos["gate"]["approved"] is True
    assert pos["transitions"] == [
        "canary_20",
        "promote_to_50",
        "promote_to_stable",
    ]

    fi = ev["fault_injection"]
    assert fi["small_sample_noise_action"] == "hold"
    assert fi["rollback_action"] == "rollback_and_block"
    assert "cache_drop_and_cost_increase" in fi["rollback_reason"]
    assert fi["canary_version_after_rollback"] is None
    assert fi["reverted_to_stable_version"] == pos["promoted_version"]
    assert fi["same_version_reregister_blocked"] is True
    assert fi["retagged_sha_reregister_blocked"] is True

    redlines = ev["redlines"]
    assert redlines["stage4_replay_mode_valid"] is True
    assert redlines["stage4_live_replay_executed"] is False
    assert redlines["control_plane_local_p95_ms"] <= 30.0
    assert redlines["question_count"] <= 9
    assert redlines["all_questions_have_unclear"] is True
    assert redlines["online_neon_calls"] == 0
    assert redlines["online_clef_calls_per_turn_eq_1"] is True


def test_acceptance_report_markdown_contains_all_spec_sections_and_cleans_temp_dir(
    tmp_path: Path,
) -> None:
    out_md = tmp_path / "v1_acceptance.md"
    summary = run_v1_acceptance_drill(
        tmp_path,
        out_markdown=out_md,
        dry_run_fixtures=True,
        replay_repeats=2,
    )

    text = out_md.read_text(encoding="utf-8")
    for required_token in (
        "[DRY_RUN_FIXTURES]",
        "Pareto Comparison (`adaptive_router` vs `original_dsh_shift_router`)",
        "pp drop (delta",
        "frozen_milestone_holdout",
        "full_split",
        "strict_common_intersection",
        "95% CI",
        "classifier_cost_usd",
        "cache_hit_ratio",
        "median_e2e_latency_ms",
        "promote_to_50",
        "promote_to_stable",
        "rollback_and_block",
        "unclear",
        "auto_gate_val",
    ):
        assert required_token in text, f"Missing expected section/token {required_token!r}"
    assert "[SIMULATED_MOCK_REPLAY]" not in text

    leftover = [p.name for p in tmp_path.iterdir() if p.name.startswith(".smartsaver_")]
    assert leftover == []
    assert out_md.with_suffix(".json").is_file()
    parsed = json.loads(out_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert parsed["all_targets_met"] == summary.all_targets_met


def test_acceptance_runner_cli_smoke_and_help_default_live(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-W", "error", "-m", "offline.replay.acceptance_runner", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    normalized_help = " ".join(help_proc.stdout.split())
    assert "--mock-replay" in normalized_help
    assert "Defaults to live Stage 4 API replay" in normalized_help

    out_md = tmp_path / "cli_report.md"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "offline.replay.acceptance_runner",
            "--workspace",
            str(tmp_path),
            "--out",
            str(out_md),
            "--dry-run-fixtures",
            "--repeats",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert out_md.is_file()
    assert out_md.with_suffix(".json").is_file()
    payload = json.loads(out_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["all_targets_met"] is True
    assert payload["replay_mode"] == "dry_run_fixture"
    assert ExportedSummary is AcceptanceSummary
    assert exported_drill is run_v1_acceptance_drill


def test_real_workspace_layout_custom_client_and_simulated_mock_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "real_ws"
    ws.mkdir()
    built = build_dry_run_fixtures(tmp_path / "seed_src")

    # Populate real workspace directory structure: data/registry/v1, data/processed/*, data/replay_tasks/tasks.jsonl, docs/config.yaml.
    (ws / "data" / "registry").mkdir(parents=True)
    shutil.copytree(built["cand_dir"], ws / "data" / "registry" / "v1")
    (ws / "data" / "processed").mkdir(parents=True)
    shutil.copy2(built["results_pq"], ws / "data" / "processed" / "benchmark_results.parquet")
    shutil.copy2(built["features_pq"], ws / "data" / "processed" / "clef_features.parquet")
    shutil.copy2(built["manifest_path"], ws / "data" / "dataset_split_manifest.json")
    shutil.copy2(built["pricing_path"], ws / "data" / "pricing_table.json")
    (ws / "data" / "processed" / "shift_router_judge_preds.json").write_text(
        json.dumps(
            {
                "commit_sha": "987c9ec76d168308fe88ba97a61a92120083b70f",
                "judge_prompt_sha256": "aea6009b103802d11e1c1adc17ff1d54f4e37c103ee940e5c644b730506bd234",
                "predictions": built["judge_preds"],
            }
        ),
        encoding="utf-8",
    )
    (ws / "data" / "replay_tasks").mkdir(parents=True)
    tasks_jsonl = ws / "data" / "replay_tasks" / "tasks.jsonl"
    tasks_jsonl.write_text(
        "\n".join(t.model_dump_json() for t in built["replay_tasks"][:2]) + "\n",
        encoding="utf-8",
    )
    (ws / "docs").mkdir(parents=True)
    (ws / "docs" / "config.yaml").write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")

    # 1. Default dry_run_fixtures=False with no custom client MUST attempt live_replay (strict load_config).
    for env_key in ("DEEPSEEK_TOKEN", "CLAUDE_TOKEN", "GPT_TOKEN", "CLOUDFLARE_TOKEN", "CLOUDFLARE_AI_URL"):
        monkeypatch.delenv(env_key, raising=False)
    with pytest.raises(ConfigError, match="Missing required environment variable"):
        run_v1_acceptance_drill(ws, ws / "out_default_live.md", dry_run_fixtures=False, replay_repeats=1)

    # Underscore-prefixed metadata keys in pricing_table.json must be filtered cleanly
    pricing_with_meta = json.loads((ws / "data" / "pricing_table.json").read_text(encoding="utf-8"))
    pricing_with_meta["_metadata_note"] = "ignored comment"
    (ws / "data" / "pricing_table.json").write_text(json.dumps(pricing_with_meta), encoding="utf-8")

    # 2. Explicit live_replay=False (--mock-replay) emits [SIMULATED_MOCK_REPLAY] and sets all_targets_met=False.
    sim_md = ws / "sim_report.md"
    sim_summary = run_v1_acceptance_drill(
        ws,
        sim_md,
        dry_run_fixtures=False,
        live_replay=False,
        replay_repeats=2,
    )
    assert sim_summary.replay_mode == "simulated_mock"
    assert sim_summary.positive_cycle_promoted is True
    assert sim_summary.fault_injection_rolled_back is True
    assert sim_summary.blocked_faulty_version is True
    assert sim_summary.evidence["redlines"]["stage4_live_replay_executed"] is False
    assert sim_summary.evidence["redlines"]["stage4_replay_mode_valid"] is False
    assert sim_summary.all_targets_met is False
    assert "[SIMULATED_MOCK_REPLAY]" in sim_md.read_text(encoding="utf-8")

    # 3. Custom injected llm_client + route_client on real layout observes actual route_client calls cleanly.
    seen_route_reqs: list[RouteRequest] = []

    class _SpyRoute:
        def route(self, req: RouteRequest) -> RouteResponse:
            seen_route_reqs.append(req)
            return RouteResponse(
                trace_id=f"obs-{len(seen_route_reqs)}",
                session_id=req.session_id,
                route_source="sidecar_routed",
                selected_model="deepseek-flash",
                thinking=None,
                fallback_chain=[],
                policy_version="v1",
                bucket="stable",
                rollout_id="rollout-v1",
                decision_reason="min_expected_loss",
                clef_called=True,
                clef_probs={"q_arch": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
                classifier_cost_usd=0.0002,
                clef_latency_ms=2.0,
                local_latency_ms=1.7,
                cache_suppressed_downgrade=False,
                cache_break=False,
                expected_cost_usd=0.001,
                selected_expected_loss=0.002,
                fallback_triggered=False,
            )

    custom_md = ws / "custom_report.md"
    custom_summary = run_v1_acceptance_drill(
        ws,
        custom_md,
        dry_run_fixtures=False,
        replay_repeats=2,
        llm_client=PrefixStatefulMockLLM(DEFAULT_PRICING),
        route_client=_SpyRoute(),
    )
    assert custom_summary.replay_mode == "custom_client"
    assert custom_summary.evidence["redlines"]["stage4_live_replay_executed"] is False
    assert custom_summary.evidence["redlines"]["stage4_replay_mode_valid"] is True
    assert custom_summary.all_targets_met is True
    assert len(seen_route_reqs) > 0
    rt_tel = custom_summary.evidence["replay"]["route_telemetry"]
    assert rt_tel["online_route_decisions"] == len(seen_route_reqs)
    assert rt_tel["control_plane_local_p95_ms"] == pytest.approx(1.7)
    assert "[SIMULATED_MOCK_REPLAY]" not in custom_md.read_text(encoding="utf-8")


def test_clone_bundle_supports_non_tree_policy_families_and_single_action(tmp_path: Path) -> None:
    qs = [
        QuestionSpec(id="q1", prompt="First?", options=["yes", "no", "unclear"]),
        QuestionSpec(id="q2", prompt="Second?", options=["yes", "no", "unclear"]),
    ]
    q_sha = compute_questions_sha256(qs)
    X = np.array(
        [
            [0.9, 0.05, 0.05, 0.2, 0.7, 0.1],
            [0.1, 0.85, 0.05, 0.8, 0.1, 0.1],
            [0.8, 0.15, 0.05, 0.3, 0.6, 0.1],
            [0.2, 0.75, 0.05, 0.7, 0.2, 0.1],
        ],
        dtype=np.float64,
    )
    y = np.array([1, 0, 1, 0], dtype=int)

    def _write_custom_bundle(name: str, family: str, model_payload: dict[str, Any], active: list[str]) -> Path:
        bdir = tmp_path / name
        bdir.mkdir(parents=True)
        (bdir / "questions.json").write_text(
            json.dumps({"schema_version": "1.0", "questions": [q.model_dump() for q in qs], "questions_sha256": q_sha}),
            encoding="utf-8",
        )
        mpath = bdir / "model.joblib"
        joblib.dump(model_payload, mpath, compress=0)
        pdoc: dict[str, Any] = {
            "schema_version": "1.0",
            "policy_version": name,
            "winner_family": family,
            "active_actions": active,
            "strong_anchor_action": "claude-opus-5-5|max",
            "flash_anchor_action": "deepseek-flash|null",
            "critical_question_ids": ["q1"],
            "classifier_cost_usd": 0.0002,
            "cache_control_config": {},
            "pricing_table": DEFAULT_PRICING,
            "questions_sha256": q_sha,
        }
        sha = compute_bundle_sha256(pdoc, q_sha, mpath.read_bytes())
        pdoc["bundle_sha256"] = sha
        (bdir / "routing_policy.json").write_text(json.dumps(pdoc), encoding="utf-8")
        (bdir / "manifest.json").write_text(
            json.dumps({"schema_version": "1.0", "policy_version": name, "bundle_sha256": sha, "questions_sha256": q_sha, "winner_family": family, "model_joblib_sha256": "orig"}),
            encoding="utf-8",
        )
        return bdir

    lr = LogisticRegression().fit(X, y)
    logreg_dir = _write_custom_bundle(
        "src_logreg",
        "l2_logreg",
        {"family": "l2_logreg", "estimators": [lr, lr], "priors": np.array([0.8, 0.5])},
        ["claude-opus-5-5|max", "deepseek-flash|null"],
    )
    scaler = StandardScaler().fit(X)
    knn_dir = _write_custom_bundle(
        "src_knn",
        "cross_source_knn_12",
        {
            "family": "cross_source_knn_12",
            "scaler": scaler,
            "Z_train": scaler.transform(X),
            "Y_train": np.array([[1.0], [0.0], [1.0], [0.0]]),
            "train_groups": np.array(["g1", "g2", "g3", "g4"], dtype=object),
            "priors": np.array([0.9]),
        },
        ["claude-opus-5-5|max"],  # single active_actions entry
    )

    for src, mode in (
        (logreg_dir, "always_strong"),
        (logreg_dir, "always_flash_bad"),
        (knn_dir, "always_strong"),
        (knn_dir, "always_flash_bad"),
    ):
        dest = tmp_path / f"{src.name}_{mode}"
        sha = _clone_bundle(src, dest, policy_version=f"v_{mode}", mode=mode)
        eng = PolicyEngine.from_bundle(dest)
        assert eng.bundle_sha256 == sha
        assert eng.policy_version == f"v_{mode}"


def test_prefix_stateful_mock_llm_drops_cache_on_provider_switch() -> None:
    llm = PrefixStatefulMockLLM(DEFAULT_PRICING)
    opus = ExecutionAction(
        model_id="claude-opus-5-5",
        thinking="max",
        base_url="https://sudocode.run",
        auth_token="tok",
        llm_type="anthropic_message",
        max_output_tokens=None,
        model_family="claude",
        endpoint_family="sudocode.run:anthropic_message",
    )
    flash = ExecutionAction(
        model_id="deepseek-flash",
        thinking=None,
        base_url="https://api.deepseek.com",
        auth_token="tok2",
        llm_type="openai_completion",
        max_output_tokens=393216,
        model_family="deepseek",
        endpoint_family="api.deepseek.com:openai_completion",
    )

    m1 = [{"role": "user", "content": "Implement dry_app.py:solve(x)"}]
    r1 = llm.complete(opus, m1, system="sys")
    assert r1.cached_tokens == 0
    assert r1.cache_write_tokens > 0

    m2 = [
        *m1,
        {"role": "assistant", "content": r1.raw_content_blocks},
        {"role": "tool", "tool_call_id": r1.tool_calls[0].id, "name": "write_file", "content": "OK"},
    ]
    r2 = llm.complete(opus, m2, system="sys")
    assert r2.cached_tokens > 0

    # Switching provider/model mid-conversation MUST incur a cold cache miss (cached_tokens == 0).
    m3_switched = [
        {"role": "user", "content": "Implement dry_app.py:solve(x)"},
        {"role": "assistant", "content": "wrote file"},
        {"role": "user", "content": "Turn 2"},
    ]
    r3 = llm.complete(flash, m3_switched, system="sys")
    assert r3.cached_tokens == 0
    assert r3.cache_write_tokens == r3.input_tokens

    # Continuing on the same provider/model with its actual assistant prefix warms up cache.
    m4_same = [
        *m3_switched,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": r3.tool_calls[0].id,
                    "type": "function",
                    "function": {
                        "name": r3.tool_calls[0].name,
                        "arguments": json.dumps(r3.tool_calls[0].arguments, ensure_ascii=False),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": r3.tool_calls[0].id, "name": "write_file", "content": "OK"},
    ]
    r4 = llm.complete(flash, m4_same, system="sys")
    assert r4.cached_tokens > 0


def test_clef_compliance_short_circuit_and_asgi_preserves_cache_cfg(tmp_path: Path) -> None:
    assert _evaluate_clef_compliance(
        [(1, "min_expected_loss"), (0, "fail_closed_attachment"), (0, "fail_closed_clipped_packet")],
        expected_clef_calls=1,
    ) == (True, 1)
    assert _evaluate_clef_compliance([(0, "min_expected_loss")]) == (False, 0)
    assert _evaluate_clef_compliance([(1, "fail_closed_attachment")]) == (False, 1)
    assert _evaluate_clef_compliance([(1, "min_expected_loss")], expected_clef_calls=2) == (False, 1)

    built = build_dry_run_fixtures(tmp_path / "built")
    bdir = built["cand_dir"]
    pdoc = json.loads((bdir / "routing_policy.json").read_text(encoding="utf-8"))
    pdoc["cache_control_config"] = {"rebound_prob": 0.77, "thinking_switch_breaks_cache": True}
    q_sha = json.loads((bdir / "questions.json").read_text(encoding="utf-8"))["questions_sha256"]
    new_sha = compute_bundle_sha256(pdoc, q_sha, (bdir / "model.joblib").read_bytes())
    pdoc["bundle_sha256"] = new_sha
    (bdir / "routing_policy.json").write_text(json.dumps(pdoc), encoding="utf-8")
    mdoc = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    mdoc["bundle_sha256"] = new_sha
    (bdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")

    cfg = _load_or_mock_config(tmp_path, tmp_path / "cfg_tmp", live_replay=False)
    db_path = tmp_path / "sidecar_test.sqlite"
    mock_jev = DryRunJevClient()
    with _ASGISidecarAdapter(
        config=cfg,
        registry_dir=built["registry_dir"],
        db_path=db_path,
        pricing_path=built["pricing_path"],
        jev_client=mock_jev,
    ) as adapter:
        eng = adapter.app.state.engines["v1"]
        assert eng.cache_cfg.rebound_prob == pytest.approx(0.77)
        assert eng.cache_cfg.thinking_switch_breaks_cache is True

        r_norm = adapter.route(RouteRequest(session_id="s1", turn_id="t0", request_text="Fix typo"))
        r_att = adapter.route(RouteRequest(session_id="s1", turn_id="t1", request_text="Inspect", has_attachment=True))
        assert r_norm.clef_called is True
        assert r_att.clef_called is False
        assert r_att.decision_reason == "fail_closed_attachment"

    tel = _collect_route_telemetry(
        cfg,
        db_path=db_path,
        observed_client=None,
        mock_jev=mock_jev,
        expected_route_calls=2,
    )
    assert tel["online_clef_compliant"] is True
    assert tel["online_clef_calls_observed"] == 1
    assert tel["online_route_decisions"] == 2
    assert tel["online_neon_calls"] == 0

    # Missing routing_decisions row (e.g. silent sidecar 500 fallback) MUST fail compliance!
    tel_missing = _collect_route_telemetry(
        cfg,
        db_path=db_path,
        observed_client=None,
        mock_jev=mock_jev,
        expected_route_calls=3,
    )
    assert tel_missing["online_clef_compliant"] is False
    assert tel_missing["online_route_decisions"] == 2

    # Verify _ASGISidecarAdapter.route accepts optional timeout_sec forwarded from harness
    with _ASGISidecarAdapter(
        config=cfg,
        registry_dir=built["registry_dir"],
        db_path=tmp_path / "timeout_kwarg.sqlite",
        pricing_path=built["pricing_path"],
        jev_client=DryRunJevClient(),
    ) as adapter2:
        r_t = adapter2.route(RouteRequest(session_id="s2", turn_id="t0", request_text="Fix typo"), timeout_sec=3.0)
        assert r_t.clef_called is True


def test_evaluate_redlines_rejects_any_spec_target_breach() -> None:
    strong = ArmMetrics(
        arm="all_strong",
        attempts=6,
        passed_attempts=6,
        pass_rate=1.0,
        total_tasks=2,
        all_repeats_passed_tasks=2,
        all_repeats_pass_rate=1.0,
        execution_cost_usd=0.6,
        classifier_cost_usd=0.0,
        total_cost_usd=0.6,
        cost_per_successful_task=0.1,
        median_e2e_latency_ms=1000.0,
        cache_hit_ratio=0.70,
        timeout_count=0,
        cost_lower_bound_count=0,
    )
    adaptive = ArmMetrics(
        arm="adaptive_router",
        attempts=6,
        passed_attempts=6,
        pass_rate=1.0,
        total_tasks=2,
        all_repeats_passed_tasks=2,
        all_repeats_pass_rate=1.0,
        execution_cost_usd=0.3,
        classifier_cost_usd=0.01,
        total_cost_usd=0.31,
        cost_per_successful_task=0.051667,
        median_e2e_latency_ms=700.0,
        cache_hit_ratio=0.68,
        timeout_count=0,
        cost_lower_bound_count=0,
    )
    base_report = ReplayReport(
        repeats=3,
        total_tasks=2,
        arms={"all_strong": strong, "adaptive_router": adaptive},
        attempts_log=[],
    )
    base_kwargs: dict[str, Any] = {
        "replay_mode": "live_replay",
        "stage4_live_replay_executed": True,
        "positive_cycle_promoted": True,
        "fault_injection_rolled_back": True,
        "blocked_faulty_version": True,
        "holdout_leakage_blocked": True,
        "small_sample_noise_held": True,
        "accuracy_drop_pp": 1.5,
        "cost_reduction_pct": 45.0,
        "strict_accuracy_drop_pp": 2.0,
        "strict_cost_reduction_pct": 50.0,
        "replay_report": base_report,
        "control_plane_local_p95_ms": 2.5,
        "question_count": 6,
        "all_questions_have_unclear": True,
        "online_clef_compliant": True,
        "online_clef_calls_observed": 6,
        "online_route_decisions": 6,
        "online_neon_calls": 0,
    }
    ok, _ = _evaluate_redlines(**base_kwargs)
    assert ok is True

    for override in (
        {"stage4_live_replay_executed": False},
        {"accuracy_drop_pp": 3.5},
        {"cost_reduction_pct": 25.0},
        {"strict_accuracy_drop_pp": 3.2},
        {"strict_cost_reduction_pct": 29.0},
        {"positive_cycle_promoted": False},
        {"fault_injection_rolled_back": False},
        {"blocked_faulty_version": False},
        {"holdout_leakage_blocked": False},
        {"small_sample_noise_held": False},
        {"control_plane_local_p95_ms": 35.0},
        {"question_count": 10},
        {"all_questions_have_unclear": False},
        {"online_clef_compliant": False},
        {"online_neon_calls": 1},
    ):
        bad_kwargs = {**base_kwargs, **override}
        met, _ = _evaluate_redlines(**bad_kwargs)
        assert met is False, f"Expected failure for {override}"

    collapsed_ad = adaptive.model_copy(update={"cache_hit_ratio": 0.40})
    collapsed_report = ReplayReport(
        repeats=3,
        total_tasks=2,
        arms={"all_strong": strong, "adaptive_router": collapsed_ad},
        attempts_log=[],
    )
    met_cache, _ = _evaluate_redlines(**{**base_kwargs, "replay_report": collapsed_report})
    assert met_cache is False

    # Replay breach cases: accuracy drop, cost reduction, and median latency
    low_acc_report = ReplayReport(
        repeats=3,
        total_tasks=2,
        arms={"all_strong": strong, "adaptive_router": adaptive.model_copy(update={"pass_rate": 0.90})},
        attempts_log=[],
    )
    met_acc, red_acc = _evaluate_redlines(**{**base_kwargs, "replay_report": low_acc_report})
    assert met_acc is False
    assert red_acc["replay_accuracy_drop_le_3pp"] is False

    high_cost_report = ReplayReport(
        repeats=3,
        total_tasks=2,
        arms={
            "all_strong": strong,
            "adaptive_router": adaptive.model_copy(update={"cost_per_successful_task": 0.08}),
        },
        attempts_log=[],
    )
    met_cost, red_cost = _evaluate_redlines(**{**base_kwargs, "replay_report": high_cost_report})
    assert met_cost is False
    assert red_cost["replay_cost_reduction_ge_30pct"] is False

    slow_report = ReplayReport(
        repeats=3,
        total_tasks=2,
        arms={
            "all_strong": strong,
            "adaptive_router": adaptive.model_copy(update={"median_e2e_latency_ms": 1200.0}),
        },
        attempts_log=[],
    )
    met_lat, red_lat = _evaluate_redlines(**{**base_kwargs, "replay_report": slow_report})
    assert met_lat is False
    assert red_lat["replay_median_e2e_latency_le_strong"] is False

    # simulated_mock must fail stage4_replay_mode_valid and all_targets_met
    met_sim, red_sim = _evaluate_redlines(
        **{
            **base_kwargs,
            "replay_mode": "simulated_mock",
            "stage4_live_replay_executed": False,
        }
    )
    assert met_sim is False
    assert red_sim["stage4_replay_mode_valid"] is False
    assert red_sim["stage4_live_replay_executed"] is False
