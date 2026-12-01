"""SQLite WAL persistence for routing decisions, orphan-safe telemetry, and rollout state."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

BucketName = Literal["stable", "canary"]
RouteSource = Literal[
    "sidecar_routed",
    "plugin_fail_closed",
    "sidecar_fallback",
    "manual_override",
]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS routing_decisions (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    rollout_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    bucket TEXT NOT NULL,
    selected_model TEXT NOT NULL,
    thinking TEXT,
    decision_reason TEXT NOT NULL,
    clef_called INTEGER NOT NULL,
    clef_probs_json TEXT NOT NULL,
    classifier_cost_usd REAL NOT NULL,
    clef_latency_ms REAL NOT NULL DEFAULT 0.0,
    local_latency_ms REAL NOT NULL DEFAULT 0.0,
    cache_suppressed_downgrade INTEGER NOT NULL DEFAULT 0,
    cache_break INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_routing_decisions_session
    ON routing_decisions (session_id, created_at);

CREATE INDEX IF NOT EXISTS idx_routing_decisions_rollout
    ON routing_decisions (rollout_id, bucket, created_at);

CREATE TABLE IF NOT EXISTS telemetry_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    policy_version TEXT,
    bucket TEXT,
    route_source TEXT NOT NULL CHECK (
        route_source IN ('sidecar_routed','plugin_fail_closed','sidecar_fallback','manual_override')
    ),
    selected_model TEXT NOT NULL,
    thinking TEXT,
    misroute_suspected INTEGER DEFAULT 0,
    fallback_triggered INTEGER DEFAULT 0,
    execution_cost_usd REAL DEFAULT 0.0,
    classifier_cost_usd REAL DEFAULT 0.0,
    cache_hit_ratio REAL,
    cache_break_count INTEGER DEFAULT 0,
    cache_break_wasted_usd REAL DEFAULT 0.0,
    e2e_latency_ms REAL,
    clef_error INTEGER DEFAULT 0,
    control_plane_error INTEGER DEFAULT 0,
    extra_json TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_trace
    ON telemetry_events (trace_id);

CREATE INDEX IF NOT EXISTS idx_telemetry_bucket_created
    ON telemetry_events (bucket, created_at);

CREATE INDEX IF NOT EXISTS idx_telemetry_session
    ON telemetry_events (session_id, created_at);

CREATE TABLE IF NOT EXISTS session_assignments (
    rollout_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    bucket TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    assigned_at REAL NOT NULL,
    PRIMARY KEY (rollout_id, session_id)
);

CREATE TABLE IF NOT EXISTS rollout_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    rollout_id TEXT NOT NULL,
    stable_version TEXT NOT NULL,
    canary_version TEXT,
    canary_ratio REAL NOT NULL DEFAULT 0.0,
    stage TEXT NOT NULL DEFAULT 'stable',
    stage_started_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS blocked_versions (
    version TEXT PRIMARY KEY,
    bundle_sha256 TEXT NOT NULL,
    blocked_at REAL NOT NULL,
    reason TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_blocked_versions_sha
    ON blocked_versions (bundle_sha256);

CREATE TABLE IF NOT EXISTS candidate_registry (
    version TEXT PRIMARY KEY,
    bundle_sha256 TEXT NOT NULL,
    registered_at REAL NOT NULL
);
"""


@dataclass(frozen=True)
class ActiveRolloutState:
    """Singleton rollout pointer persisted in SQLite."""

    rollout_id: str
    stable_version: str
    canary_version: str | None
    canary_ratio: float
    stage: str
    stage_started_at: float
    updated_at: float


@dataclass(frozen=True)
class SessionAssignment:
    """Sticky session-to-bucket/version binding."""

    rollout_id: str
    session_id: str
    bucket: BucketName
    policy_version: str
    assigned_at: float


def _serialize_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


class SQLiteStore:
    """Thread-safe SQLite WAL store shared across sidecar API, bucketer, and rollout controller."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth: int = 0
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=5.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._finalizer = weakref.finalize(self, self._conn.close)
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=OFF;")
            self._conn.executescript(_SCHEMA_SQL)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire thread lock and execute an atomic savepoint-reentrant SQLite transaction."""
        with self._lock:
            depth = self._tx_depth
            if depth == 0:
                self._conn.execute("BEGIN IMMEDIATE")
                self._tx_depth = 1
                try:
                    yield self._conn
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
                finally:
                    self._tx_depth = 0
            else:
                sp_name = f"sp_{depth}"
                self._conn.execute(f"SAVEPOINT {sp_name}")
                self._tx_depth = depth + 1
                try:
                    yield self._conn
                    self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                    raise
                finally:
                    self._tx_depth = depth

    def get_journal_mode(self) -> str:
        """Return the active SQLite journal mode (expected 'wal')."""
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row is not None else "unknown"

    def get_active_state(self) -> ActiveRolloutState | None:
        """Return the active singleton rollout state, or None if not yet initialized."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT rollout_id, stable_version, canary_version, canary_ratio,
                       stage, stage_started_at, updated_at
                FROM rollout_state
                WHERE id = 1
                """
            ).fetchone()
            if row is None:
                return None
            return ActiveRolloutState(
                rollout_id=str(row["rollout_id"]),
                stable_version=str(row["stable_version"]),
                canary_version=(
                    str(row["canary_version"]) if row["canary_version"] is not None else None
                ),
                canary_ratio=float(row["canary_ratio"]),
                stage=str(row["stage"]),
                stage_started_at=float(row["stage_started_at"]),
                updated_at=float(row["updated_at"]),
            )

    def set_active_state(
        self,
        state: ActiveRolloutState | None = None,
        *,
        rollout_id: str | None = None,
        stable_version: str | None = None,
        canary_version: str | None = None,
        canary_ratio: float | None = None,
        stage: str | None = None,
        stage_started_at: float | None = None,
        updated_at: float | None = None,
    ) -> ActiveRolloutState:
        """Atomically insert or update the singleton rollout_state row."""
        now = time.time()
        if state is not None:
            resolved = state
        else:
            if not rollout_id or not stable_version:
                raise ValueError("rollout_id and stable_version are required")
            resolved = ActiveRolloutState(
                rollout_id=rollout_id,
                stable_version=stable_version,
                canary_version=canary_version,
                canary_ratio=0.0 if canary_ratio is None else float(canary_ratio),
                stage="stable" if stage is None else stage,
                stage_started_at=now if stage_started_at is None else float(stage_started_at),
                updated_at=now if updated_at is None else float(updated_at),
            )

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO rollout_state (
                    id, rollout_id, stable_version, canary_version,
                    canary_ratio, stage, stage_started_at, updated_at
                )
                VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    rollout_id = excluded.rollout_id,
                    stable_version = excluded.stable_version,
                    canary_version = excluded.canary_version,
                    canary_ratio = excluded.canary_ratio,
                    stage = excluded.stage,
                    stage_started_at = excluded.stage_started_at,
                    updated_at = excluded.updated_at
                """,
                (
                    resolved.rollout_id,
                    resolved.stable_version,
                    resolved.canary_version,
                    float(resolved.canary_ratio),
                    resolved.stage,
                    float(resolved.stage_started_at),
                    float(resolved.updated_at),
                ),
            )
        return resolved

    def block_version(
        self,
        version: str,
        bundle_sha256: str,
        reason: str,
        blocked_at: float | None = None,
    ) -> None:
        """Add or update a permanently blocked policy version and bundle SHA-256."""
        ts = time.time() if blocked_at is None else float(blocked_at)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO blocked_versions (version, bundle_sha256, blocked_at, reason)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    bundle_sha256 = excluded.bundle_sha256,
                    blocked_at = excluded.blocked_at,
                    reason = excluded.reason
                """,
                (version, bundle_sha256, ts, reason),
            )

    def is_version_blocked(
        self,
        version: str,
        bundle_sha256: str | None = None,
    ) -> bool:
        """Return True if either ``version`` or ``bundle_sha256`` is in blocked_versions."""
        with self._lock:
            if bundle_sha256:
                row = self._conn.execute(
                    """
                    SELECT 1 FROM blocked_versions
                    WHERE version = ? OR bundle_sha256 = ?
                    LIMIT 1
                    """,
                    (version, bundle_sha256),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT 1 FROM blocked_versions WHERE version = ? LIMIT 1",
                    (version,),
                ).fetchone()
            return row is not None

    def list_blocked_versions(self) -> list[dict[str, Any]]:
        """List all blocked policy versions ordered by block timestamp."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT version, bundle_sha256, blocked_at, reason
                FROM blocked_versions
                ORDER BY blocked_at ASC, version ASC
                """
            ).fetchall()
            return [
                {
                    "version": str(r["version"]),
                    "bundle_sha256": str(r["bundle_sha256"]),
                    "blocked_at": float(r["blocked_at"]),
                    "reason": str(r["reason"]),
                }
                for r in rows
            ]

    def save_candidate_bundle(
        self,
        version: str,
        bundle_sha256: str,
        registered_at: float | None = None,
    ) -> None:
        """Persist candidate version-to-bundle_sha256 mapping for atomic rollback blocking."""
        ts = time.time() if registered_at is None else float(registered_at)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO candidate_registry (version, bundle_sha256, registered_at)
                VALUES (?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    bundle_sha256 = excluded.bundle_sha256,
                    registered_at = excluded.registered_at
                """,
                (version, bundle_sha256, ts),
            )

    def get_candidate_bundle_sha256(self, version: str) -> str | None:
        """Fetch persisted bundle_sha256 for ``version`` if registered."""
        with self._lock:
            row = self._conn.execute(
                "SELECT bundle_sha256 FROM candidate_registry WHERE version = ? LIMIT 1",
                (version,),
            ).fetchone()
            return str(row["bundle_sha256"]) if row is not None else None

    @staticmethod
    def _row_to_telemetry_dict(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "session_id": str(r["session_id"]),
            "policy_version": (
                str(r["policy_version"]) if r["policy_version"] is not None else None
            ),
            "bucket": str(r["bucket"]) if r["bucket"] is not None else None,
            "route_source": str(r["route_source"]),
            "misroute_suspected": int(r["misroute_suspected"] or 0),
            "fallback_triggered": int(r["fallback_triggered"] or 0),
            "execution_cost_usd": float(r["execution_cost_usd"] or 0.0),
            "classifier_cost_usd": float(r["classifier_cost_usd"] or 0.0),
            "cache_hit_ratio": (
                float(r["cache_hit_ratio"])
                if r["cache_hit_ratio"] is not None
                else None
            ),
            "e2e_latency_ms": (
                float(r["e2e_latency_ms"])
                if r["e2e_latency_ms"] is not None
                else None
            ),
            "clef_error": int(r["clef_error"] or 0),
            "control_plane_error": int(r["control_plane_error"] or 0),
            "extra_json": str(r["extra_json"]) if r["extra_json"] is not None else None,
            "created_at": float(r["created_at"]),
        }

    def get_telemetry_since(self, since_ts: float) -> list[dict[str, Any]]:
        """Fetch all telemetry rows in ``[since_ts, +inf)`` ordered chronologically."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT session_id, policy_version, bucket, route_source,
                       misroute_suspected, fallback_triggered,
                       execution_cost_usd, classifier_cost_usd,
                       cache_hit_ratio, e2e_latency_ms,
                       clef_error, control_plane_error, extra_json, created_at
                FROM telemetry_events
                WHERE created_at >= ?
                ORDER BY created_at ASC, id ASC
                """,
                (float(since_ts),),
            ).fetchall()
            return [self._row_to_telemetry_dict(r) for r in rows]

    def get_bucket_telemetry_since(
        self,
        *,
        bucket: BucketName,
        policy_version: str | None,
        since_ts: float,
    ) -> list[dict[str, Any]]:
        """Fetch telemetry rows in ``[since_ts, +inf)`` using direct SQL bucket/version columns.

        Note: This is a direct bucket lookup helper and does not apply
        ``resolve_fallback_bucket`` cross-language fallback attribution for
        unattributed ``sidecar_fallback`` events (see ``RolloutController``).
        """
        where_filter = (
            "bucket = ?"
            if policy_version is None
            else (
                "((bucket = ? AND (policy_version IS NULL OR policy_version = ? "
                "OR (route_source = 'sidecar_fallback' AND policy_version = 'fallback'))) "
                "OR (bucket IS NULL AND policy_version = ?))"
            )
        )
        params: tuple[Any, ...] = (
            (float(since_ts), bucket)
            if policy_version is None
            else (float(since_ts), bucket, policy_version, policy_version)
        )
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT session_id, policy_version, bucket, route_source,
                       misroute_suspected, fallback_triggered,
                       execution_cost_usd, classifier_cost_usd,
                       cache_hit_ratio, e2e_latency_ms,
                       clef_error, control_plane_error, extra_json, created_at
                FROM telemetry_events
                WHERE created_at >= ?
                  AND {where_filter}
                ORDER BY created_at ASC, id ASC
                """,
                params,
            ).fetchall()
            return [self._row_to_telemetry_dict(r) for r in rows]

    def get_bucket_routing_latencies_since(
        self,
        *,
        bucket: BucketName,
        policy_version: str | None,
        since_ts: float,
    ) -> list[float]:
        """Fetch control-plane routing latencies (clef + local ms) for ``bucket`` since ``since_ts``."""
        version_filter = "" if policy_version is None else "AND policy_version = ?"
        params: tuple[Any, ...] = (
            (float(since_ts), bucket)
            if policy_version is None
            else (float(since_ts), bucket, policy_version)
        )
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT (clef_latency_ms + local_latency_ms) AS total_cp_ms
                FROM routing_decisions
                WHERE created_at >= ?
                  AND bucket = ?
                  {version_filter}
                ORDER BY created_at ASC
                """,
                params,
            ).fetchall()
            return [float(r["total_cp_ms"]) for r in rows if r["total_cp_ms"] is not None]

    def get_session_assignment(
        self,
        rollout_id: str,
        session_id: str,
    ) -> SessionAssignment | None:
        """Fetch sticky bucket assignment for ``(rollout_id, session_id)`` if present."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT rollout_id, session_id, bucket, policy_version, assigned_at
                FROM session_assignments
                WHERE rollout_id = ? AND session_id = ?
                """,
                (rollout_id, session_id),
            ).fetchone()
            if row is None:
                return None
            bucket_raw = str(row["bucket"])
            bucket: BucketName = "canary" if bucket_raw == "canary" else "stable"
            return SessionAssignment(
                rollout_id=str(row["rollout_id"]),
                session_id=str(row["session_id"]),
                bucket=bucket,
                policy_version=str(row["policy_version"]),
                assigned_at=float(row["assigned_at"]),
            )

    def save_session_assignment(
        self,
        rollout_id: str,
        session_id: str,
        bucket: BucketName,
        policy_version: str,
        assigned_at: float | None = None,
    ) -> SessionAssignment:
        """Persist or update sticky session assignment in SQLite."""
        ts = time.time() if assigned_at is None else float(assigned_at)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO session_assignments (
                    rollout_id, session_id, bucket, policy_version, assigned_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(rollout_id, session_id) DO UPDATE SET
                    bucket = excluded.bucket,
                    policy_version = excluded.policy_version,
                    assigned_at = excluded.assigned_at
                """,
                (rollout_id, session_id, bucket, policy_version, ts),
            )
        return SessionAssignment(
            rollout_id=rollout_id,
            session_id=session_id,
            bucket=bucket,
            policy_version=policy_version,
            assigned_at=ts,
        )

    def insert_routing_decision(
        self,
        *,
        trace_id: str,
        session_id: str,
        rollout_id: str,
        policy_version: str,
        bucket: str,
        selected_model: str,
        thinking: str | None,
        decision_reason: str,
        clef_called: bool | int,
        clef_probs: Mapping[str, Mapping[str, float]] | str,
        classifier_cost_usd: float,
        clef_latency_ms: float = 0.0,
        local_latency_ms: float = 0.0,
        cache_suppressed_downgrade: bool | int = False,
        cache_break: bool | int = False,
        created_at: float | None = None,
    ) -> str:
        """Persist one routing decision row including full frozen question probabilities."""
        ts = time.time() if created_at is None else float(created_at)
        probs_json = (
            clef_probs if isinstance(clef_probs, str) else _serialize_json(clef_probs)
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO routing_decisions (
                    trace_id, session_id, rollout_id, policy_version, bucket,
                    selected_model, thinking, decision_reason, clef_called,
                    clef_probs_json, classifier_cost_usd, clef_latency_ms,
                    local_latency_ms, cache_suppressed_downgrade, cache_break, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    session_id,
                    rollout_id,
                    policy_version,
                    bucket,
                    selected_model,
                    thinking,
                    decision_reason,
                    int(bool(clef_called)),
                    probs_json,
                    float(classifier_cost_usd),
                    float(clef_latency_ms),
                    float(local_latency_ms),
                    int(bool(cache_suppressed_downgrade)),
                    int(bool(cache_break)),
                    ts,
                ),
            )
        return trace_id

    def insert_telemetry_event(
        self,
        *,
        trace_id: str,
        session_id: str,
        route_source: RouteSource | str,
        selected_model: str,
        policy_version: str | None = None,
        bucket: str | None = None,
        thinking: str | None = None,
        misroute_suspected: bool | int = False,
        fallback_triggered: bool | int = False,
        execution_cost_usd: float = 0.0,
        classifier_cost_usd: float = 0.0,
        cache_hit_ratio: float | None = None,
        cache_break_count: int = 0,
        cache_break_wasted_usd: float = 0.0,
        e2e_latency_ms: float | None = None,
        clef_error: bool | int = False,
        control_plane_error: bool | int = False,
        extra: Mapping[str, Any] | str | None = None,
        created_at: float | None = None,
    ) -> int:
        """Persist one telemetry event (allows orphan plugin-generated trace_ids)."""
        ts = time.time() if created_at is None else float(created_at)
        if extra is None:
            extra_json: str | None = None
        elif isinstance(extra, str):
            extra_json = extra
        else:
            extra_json = _serialize_json(extra) if extra else None

        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO telemetry_events (
                    trace_id, session_id, policy_version, bucket, route_source,
                    selected_model, thinking, misroute_suspected, fallback_triggered,
                    execution_cost_usd, classifier_cost_usd, cache_hit_ratio,
                    cache_break_count, cache_break_wasted_usd, e2e_latency_ms,
                    clef_error, control_plane_error, extra_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    session_id,
                    policy_version,
                    bucket,
                    str(route_source),
                    selected_model,
                    thinking,
                    int(bool(misroute_suspected)),
                    int(bool(fallback_triggered)),
                    float(execution_cost_usd),
                    float(classifier_cost_usd),
                    None if cache_hit_ratio is None else float(cache_hit_ratio),
                    int(cache_break_count),
                    float(cache_break_wasted_usd),
                    None if e2e_latency_ms is None else float(e2e_latency_ms),
                    int(bool(clef_error)),
                    int(bool(control_plane_error)),
                    extra_json,
                    ts,
                ),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def get_counts(self) -> dict[str, int]:
        """Return row counts across core control-plane tables."""
        with self._lock:
            tables = (
                "routing_decisions",
                "telemetry_events",
                "session_assignments",
                "blocked_versions",
            )
            counts: dict[str, int] = {}
            for table in tables:
                row = self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                counts[table] = int(row[0]) if row is not None else 0
            return counts

    def close(self) -> None:
        """Close the SQLite connection idempotently."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._finalizer()

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
