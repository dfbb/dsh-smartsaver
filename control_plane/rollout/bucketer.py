"""Deterministic SHA-256 session bucketing with sticky assignments and safe fallback."""

from __future__ import annotations

import hashlib
import math
from typing import Literal

from control_plane.storage.db import BucketName, SQLiteStore


def hash_to_unit_interval(rollout_id: str, session_id: str) -> float:
    """Deterministically map ``(rollout_id, session_id)`` into ``[0.0, 1.0)``."""
    digest = hashlib.sha256(f"{rollout_id}:{session_id}".encode("utf-8")).digest()
    # Top 53 bits ensure exact IEEE-754 float64 representation strictly less than 1.0.
    return float(int.from_bytes(digest[:8], "big") >> 11) / float(1 << 53)


def assign_bucket(
    store: SQLiteStore,
    session_id: str,
    rollout_id: str,
    stable_version: str,
    canary_version: str | None,
    canary_ratio: float,
) -> tuple[BucketName, str]:
    """Assign ``session_id`` with sticky persistence and automatic blocked-canary fallback."""
    if not session_id or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if not rollout_id or not rollout_id.strip():
        raise ValueError("rollout_id must be a non-empty string")
    if not stable_version or not stable_version.strip():
        raise ValueError("stable_version must be a non-empty string")
    if canary_version is not None and not canary_version.strip():
        canary_version = None
    if math.isnan(canary_ratio) or not (0.0 <= canary_ratio <= 1.0):
        raise ValueError(f"canary_ratio must be in [0.0, 1.0], got {canary_ratio!r}")

    with store.transaction():
        existing = store.get_session_assignment(rollout_id, session_id)
        if existing is not None:
            if existing.bucket == "canary":
                existing_sha = store.get_candidate_bundle_sha256(existing.policy_version)
                canary_valid = (
                    canary_version is not None
                    and canary_ratio > 0.0
                    and existing.policy_version == canary_version
                    and not store.is_version_blocked(existing.policy_version, existing_sha)
                )
                if canary_valid:
                    return ("canary", existing.policy_version)
                store.save_session_assignment(
                    rollout_id, session_id, "stable", stable_version
                )
                return ("stable", stable_version)

            if existing.policy_version != stable_version or store.is_version_blocked(
                existing.policy_version
            ):
                store.save_session_assignment(
                    rollout_id, session_id, "stable", stable_version
                )
            return ("stable", stable_version)

        canary_sha = (
            store.get_candidate_bundle_sha256(canary_version)
            if canary_version is not None
            else None
        )
        canary_eligible = (
            canary_version is not None
            and canary_ratio > 0.0
            and not store.is_version_blocked(canary_version, canary_sha)
        )
        if canary_eligible and hash_to_unit_interval(rollout_id, session_id) < canary_ratio:
            assert canary_version is not None
            bucket: Literal["stable", "canary"] = "canary"
            version = canary_version
        else:
            bucket = "stable"
            version = stable_version

        store.save_session_assignment(rollout_id, session_id, bucket, version)
        return (bucket, version)
