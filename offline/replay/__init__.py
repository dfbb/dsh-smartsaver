"""Multi-protocol 3-repeat replay harness for verifiable multi-turn coding and terminal tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from offline.replay.harness import (
    ALL_REPLAY_ARMS,
    ArmMetrics,
    AttemptRecord,
    ReplayReport,
    ReplayTask,
    load_replay_tasks,
    run_four_baseline_replay,
)
from offline.replay.multi_protocol_client import (
    LLMCallError,
    LLMCallResult,
    MultiProtocolLLMClient,
    ToolCall,
    sanitize_messages_for_transition,
)

if TYPE_CHECKING:
    from offline.replay.acceptance_runner import AcceptanceSummary, run_v1_acceptance_drill


def __getattr__(name: str) -> Any:
    if name in {"AcceptanceSummary", "run_v1_acceptance_drill"}:
        from offline.replay import acceptance_runner

        return getattr(acceptance_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ALL_REPLAY_ARMS",
    "AcceptanceSummary",
    "ArmMetrics",
    "AttemptRecord",
    "LLMCallError",
    "LLMCallResult",
    "MultiProtocolLLMClient",
    "ReplayReport",
    "ReplayTask",
    "ToolCall",
    "load_replay_tasks",
    "run_four_baseline_replay",
    "run_v1_acceptance_drill",
    "sanitize_messages_for_transition",
]
