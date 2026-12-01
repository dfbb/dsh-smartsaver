"""P5 auto-evolution: misroute mining, incremental feature updates, and auto_gate_val gating."""

from offline.evolution.gate import (
    EvolutionGateDecision,
    ensure_candidate_question_features,
    evaluate_evolution_gate,
    promote_if_passed,
    validate_evolution_questions,
)
from offline.evolution.misroute_miner import (
    MisroutePacketSummary,
    MisrouteSample,
    mine_misroute_packet,
)

__all__ = [
    "EvolutionGateDecision",
    "MisroutePacketSummary",
    "MisrouteSample",
    "ensure_candidate_question_features",
    "evaluate_evolution_gate",
    "mine_misroute_packet",
    "promote_if_passed",
    "validate_evolution_questions",
]
