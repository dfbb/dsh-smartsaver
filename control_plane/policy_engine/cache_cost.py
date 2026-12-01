"""Prompt Cache warm/cold cost modeling and switching friction utilities (§9.5)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from control_plane.config_loader.loader import ExecutionAction, ThinkingMode


@dataclass(frozen=True)
class CacheState:
    """Observed prompt-cache state at routing time."""

    sticky_model: str | None = None
    sticky_thinking: str | None = None
    sticky_model_family: str | None = None
    sticky_endpoint_family: str | None = None
    prefix_tokens: int = 0
    expected_new_tokens: int = 0
    seconds_since_last_turn: float = 0.0
    cache_ttl_sec: float = 300.0

    def __post_init__(self) -> None:
        if self.prefix_tokens < 0:
            raise ValueError(f"prefix_tokens must be >= 0, got {self.prefix_tokens}")
        if self.expected_new_tokens < 0:
            raise ValueError(
                f"expected_new_tokens must be >= 0, got {self.expected_new_tokens}"
            )
        if self.seconds_since_last_turn < 0.0 or math.isnan(self.seconds_since_last_turn):
            raise ValueError(
                "seconds_since_last_turn must be >= 0 and non-NaN, "
                f"got {self.seconds_since_last_turn}"
            )
        if self.cache_ttl_sec < 0.0 or math.isnan(self.cache_ttl_sec):
            raise ValueError(
                f"cache_ttl_sec must be >= 0 and non-NaN, got {self.cache_ttl_sec}"
            )


@dataclass(frozen=True)
class CacheControlConfig:
    """Configuration governing Prompt Cache protection, hysteresis, and fail-closed guards."""

    downgrade_suppress_tokens: int = 16000
    hysteresis_rel_margin: float = 0.15
    hysteresis_abs_usd: float = 0.002
    same_family_penalty_factor: float = 1.5
    cross_endpoint_penalty_factor: float = 2.0
    thinking_switch_breaks_cache: bool = False
    rebound_prob: float = 0.35
    critical_unclear_threshold: float = 0.50
    default_rework_cost_usd: float = 0.50
    default_latency_weight: float = 0.0
    base_switch_friction_usd: float = 0.001

    def __post_init__(self) -> None:
        if self.downgrade_suppress_tokens < 0:
            raise ValueError("downgrade_suppress_tokens must be >= 0")
        if not 0.0 <= self.hysteresis_rel_margin <= 1.0:
            raise ValueError("hysteresis_rel_margin must be in [0, 1]")
        if self.hysteresis_abs_usd < 0.0:
            raise ValueError("hysteresis_abs_usd must be >= 0")
        if self.same_family_penalty_factor < 0.0 or self.cross_endpoint_penalty_factor < 0.0:
            raise ValueError("penalty factors must be >= 0")
        if not 0.0 <= self.rebound_prob <= 1.0:
            raise ValueError("rebound_prob must be in [0, 1]")
        if not 0.0 <= self.critical_unclear_threshold <= 1.0:
            raise ValueError("critical_unclear_threshold must be in [0, 1]")


def _default_cache_write_price(in_price: float, llm_type: str | None, model_id: str) -> float:
    is_anthropic = llm_type == "anthropic_message" or model_id.lower().startswith("claude")
    return in_price * 1.25 if is_anthropic else in_price


def resolve_model_pricing(
    model_id: str,
    pricing: Mapping[str, Mapping[str, float]],
    *,
    llm_type: str | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(in, cached_in, out, cache_write)`` USD per 1M tokens for ``model_id``."""
    entry = pricing.get(model_id)
    if entry is None:
        raise ValueError(f"Missing pricing entry for model {model_id!r}")
    in_price = float(entry["in"])
    cached_in_price = float(entry["cached_in"])
    out_price = float(entry["out"])
    default_cw = _default_cache_write_price(in_price, llm_type, model_id)
    cache_write_price = float(entry.get("cache_write", default_cw))
    return in_price, cached_in_price, out_price, cache_write_price


def is_cache_ttl_active(cache_state: CacheState) -> bool:
    """Return True if sticky session cache has not yet expired past its TTL."""
    return (
        cache_state.sticky_model is not None
        and cache_state.cache_ttl_sec > 0.0
        and cache_state.seconds_since_last_turn <= cache_state.cache_ttl_sec
    )


def is_action_cache_warm(
    action: ExecutionAction,
    cache_state: CacheState,
    cfg: CacheControlConfig,
) -> bool:
    """Strictly check warm-cache eligibility: same model, within TTL, and compatible thinking."""
    if not is_cache_ttl_active(cache_state):
        return False
    if action.model_id != cache_state.sticky_model:
        return False
    if (
        cache_state.sticky_endpoint_family is not None
        and action.endpoint_family != cache_state.sticky_endpoint_family
    ):
        return False
    if cfg.thinking_switch_breaks_cache and action.thinking != cache_state.sticky_thinking:
        return False
    return True


def is_cheaper_model(
    candidate_model: str,
    reference_model: str,
    pricing: Mapping[str, Mapping[str, float]],
) -> bool:
    """Return True if ``candidate_model`` has strictly lower unit token pricing than ``reference_model``."""
    cand_entry = pricing.get(candidate_model)
    ref_entry = pricing.get(reference_model)
    if cand_entry is None or ref_entry is None:
        return False
    cand_rate = float(cand_entry["in"]) + float(cand_entry["out"])
    ref_rate = float(ref_entry["in"]) + float(ref_entry["out"])
    return cand_rate < ref_rate


def estimate_effective_cost(
    action: ExecutionAction,
    cache_state: CacheState,
    pricing: Mapping[str, Mapping[str, float]],
    cfg: CacheControlConfig,
    *,
    expected_output_tokens: int = 1000,
) -> tuple[float, bool]:
    """Compute effective turn cost (USD) and ``is_cache_warm`` per §9.5 cold/warm equation."""
    if expected_output_tokens < 0:
        raise ValueError(f"expected_output_tokens must be >= 0, got {expected_output_tokens}")

    in_price, cached_in_price, out_price, cache_write_price = resolve_model_pricing(
        action.model_id, pricing, llm_type=action.llm_type
    )
    warm = is_action_cache_warm(action, cache_state, cfg)
    per_m = 1_000_000.0
    c_out = expected_output_tokens * out_price / per_m

    if warm:
        effective_cost = (
            cache_state.prefix_tokens * cached_in_price
            + cache_state.expected_new_tokens * in_price
        ) / per_m + c_out
        return float(effective_cost), True

    cold_tokens = cache_state.prefix_tokens + cache_state.expected_new_tokens
    effective_cost = cold_tokens * cache_write_price / per_m + c_out

    # Add expected downgrade rebound penalty when abandoning a warm stronger sticky cache.
    if (
        is_cache_ttl_active(cache_state)
        and cache_state.sticky_model is not None
        and cache_state.sticky_model != action.model_id
        and cache_state.prefix_tokens > 0
        and is_cheaper_model(action.model_id, cache_state.sticky_model, pricing)
    ):
        sticky_llm_type: str | None = None
        if cache_state.sticky_endpoint_family and ":" in cache_state.sticky_endpoint_family:
            sticky_llm_type = cache_state.sticky_endpoint_family.rsplit(":", 1)[-1]
        _, _, _, sticky_cw = resolve_model_pricing(
            cache_state.sticky_model, pricing, llm_type=sticky_llm_type
        )
        rebound = cfg.rebound_prob * (cache_state.prefix_tokens * sticky_cw / per_m)
        effective_cost += rebound

    return float(effective_cost), False


def compute_switch_friction_usd(
    action: ExecutionAction,
    cache_state: CacheState,
    cfg: CacheControlConfig,
) -> float:
    """Compute switching friction scaled by same-family vs cross-endpoint penalty factors."""
    if not is_cache_ttl_active(cache_state) or is_action_cache_warm(action, cache_state, cfg):
        return 0.0
    if action.model_id == cache_state.sticky_model:
        # Same model, different thinking mode when thinking_switch_breaks_cache is True.
        return float(cfg.base_switch_friction_usd)
    if (
        cache_state.sticky_endpoint_family is not None
        and action.endpoint_family != cache_state.sticky_endpoint_family
    ):
        return float(cfg.base_switch_friction_usd * cfg.cross_endpoint_penalty_factor)
    if (
        cache_state.sticky_model_family is not None
        and action.model_family == cache_state.sticky_model_family
    ):
        return float(cfg.base_switch_friction_usd * cfg.same_family_penalty_factor)
    return float(cfg.base_switch_friction_usd * cfg.cross_endpoint_penalty_factor)
