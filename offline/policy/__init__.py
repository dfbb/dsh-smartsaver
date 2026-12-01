"""Offline P3 policy training, bundle freezing, and 4-baseline evaluation."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "BaselineArmMetrics",
    "BaselineComparisonReport",
    "CandidateEvaluation",
    "POLICY_FAMILIES",
    "SplitEvaluationScope",
    "TrainingReport",
    "evaluate_four_baselines",
    "impute_missing_costs",
    "train_and_select_policy",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "BaselineArmMetrics": ("offline.policy.baselines", "BaselineArmMetrics"),
    "BaselineComparisonReport": ("offline.policy.baselines", "BaselineComparisonReport"),
    "SplitEvaluationScope": ("offline.policy.baselines", "SplitEvaluationScope"),
    "evaluate_four_baselines": ("offline.policy.baselines", "evaluate_four_baselines"),
    "CandidateEvaluation": ("offline.policy.trainer", "CandidateEvaluation"),
    "POLICY_FAMILIES": ("offline.policy.trainer", "POLICY_FAMILIES"),
    "TrainingReport": ("offline.policy.trainer", "TrainingReport"),
    "impute_missing_costs": ("offline.policy.trainer", "impute_missing_costs"),
    "train_and_select_policy": ("offline.policy.trainer", "train_and_select_policy"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    return getattr(import_module(mod_name), attr_name)
