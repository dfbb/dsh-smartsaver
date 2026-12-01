"""Rollout bucketing and canary management package."""

from control_plane.rollout.bucketer import assign_bucket, hash_to_unit_interval
from control_plane.rollout.controller import (
    BucketMetrics,
    RolloutController,
    RolloutThresholds,
    TransitionAction,
    TransitionActionType,
    resolve_fallback_bucket,
)

__all__ = [
    "BucketMetrics",
    "RolloutController",
    "RolloutThresholds",
    "TransitionAction",
    "TransitionActionType",
    "assign_bucket",
    "hash_to_unit_interval",
    "resolve_fallback_bucket",
]
