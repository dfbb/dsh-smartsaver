from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from offline.replay import AcceptanceSummary as ExportedSummary
from offline.replay import run_v1_acceptance_drill as exported_drill
from offline.replay.acceptance_runner import (
    AcceptanceSummary,
    _evaluate_redlines,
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
    assert redlines["control_plane_local_p95_ms"] <= 30.0
    assert redlines["question_count"] <= 9
    assert redlines["all_questions_have_unclear"] is True
    assert redlines["online_neon_calls"] == 0
    assert redlines["online_clef_calls_per_turn"] == 1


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

    # No stray isolated drill directories left behind inside workspace_dir.
    leftover = [p.name for p in tmp_path.iterdir() if p.name.startswith(".smartsaver_")]
    assert leftover == []
    assert out_md.with_suffix(".json").is_file()
    parsed = json.loads(out_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert parsed["all_targets_met"] == summary.all_targets_met


def test_acceptance_runner_cli_smoke(tmp_path: Path) -> None:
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
    assert ExportedSummary is AcceptanceSummary
    assert exported_drill is run_v1_acceptance_drill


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
    base_kwargs = {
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
        "online_clef_calls_per_turn": 1,
    }
    ok, _ = _evaluate_redlines(**base_kwargs)
    assert ok is True

    for override in (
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
        {"online_clef_calls_per_turn": 2},
    ):
        bad_kwargs = {**base_kwargs, **override}
        met, _ = _evaluate_redlines(**bad_kwargs)
        assert met is False, f"Expected failure for {override}"

    # Cache collapse (>10pp drop vs strong) must also fail all_targets_met.
    collapsed_ad = adaptive.model_copy(update={"cache_hit_ratio": 0.40})
    collapsed_report = ReplayReport(
        repeats=3,
        total_tasks=2,
        arms={"all_strong": strong, "adaptive_router": collapsed_ad},
        attempts_log=[],
    )
    met_cache, _ = _evaluate_redlines(**{**base_kwargs, "replay_report": collapsed_report})
    assert met_cache is False
