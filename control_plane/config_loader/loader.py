"""Load and validate docs/config.yaml with strict env expansion and role separation."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml

ThinkingMode = Literal["none", "max"]
LlmType = Literal["anthropic_message", "openai_completion", "openai_response"]
ActionKey = tuple[str, ThinkingMode | None]

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_VALID_LLM_TYPES: tuple[LlmType, ...] = (
    "anthropic_message",
    "openai_completion",
    "openai_response",
)
_KNOWN_MODEL_FAMILIES: tuple[str, ...] = (
    "claude",
    "gpt",
    "deepseek",
    "kimi",
    "glm",
    "neon",
)


class ConfigError(ValueError):
    """Raised when config.yaml is invalid or misses required environment variables."""


@dataclass(frozen=True)
class ExecutionAction:
    """Single candidate execution action expanded from docs/config.yaml."""

    model_id: str
    thinking: ThinkingMode | None
    base_url: str
    auth_token: str
    llm_type: LlmType
    max_output_tokens: int | None
    model_family: str
    endpoint_family: str


@dataclass(frozen=True)
class DecisionModelConfig:
    """Classifier/decision model configuration separated from execution actions."""

    model_id: str
    base_url: str
    auth_token: str
    llm_type: str


@dataclass(frozen=True)
class LoadedConfig:
    """Validated runtime configuration separating decision classifier and execution pool."""

    decision_model: DecisionModelConfig
    execution_actions: list[ExecutionAction]
    flash_anchor: ExecutionAction
    strong_anchor: ExecutionAction
    raw_entries_count: int


def _expand_env(raw_value: object, field_name: str, env_map: Mapping[str, str]) -> str:
    """Expand ${VAR} references using env_map and fail fast on missing or unexpanded values."""
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ConfigError(f"Field {field_name!r} must be a non-empty string")

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        val = env_map.get(var_name)
        if val is None or not val.strip():
            raise ConfigError(f"Missing required environment variable {var_name!r} for {field_name!r}")
        return val

    expanded = _ENV_PATTERN.sub(_replace, raw_value).strip()
    if not expanded:
        raise ConfigError(f"Field {field_name!r} expanded to an empty string")
    if "${" in expanded:
        raise ConfigError(f"Field {field_name!r} contains unexpanded placeholder")
    return expanded


def _derive_model_family(model_id: str) -> str:
    """Map model ID to canonical family so shared hosts (e.g. sudocode.run) stay separated."""
    lowered = model_id.lower()
    for family in _KNOWN_MODEL_FAMILIES:
        if lowered.startswith(family):
            return family
    return lowered.split("-", 1)[0]


def _derive_endpoint_family(base_url: str, llm_type: LlmType) -> str:
    """Build endpoint_family from URL netloc and protocol type."""
    parsed = urlparse(base_url)
    if not parsed.netloc:
        raise ConfigError(f"Invalid llm_base_url without host/netloc: {base_url!r}")
    return f"{parsed.netloc}:{llm_type}"


def _parse_max_output_tokens(entry: Mapping[str, object]) -> int | None:
    raw = entry.get("max_output_tokens")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ConfigError(f"Invalid max_output_tokens value: {raw!r}")
    return raw


def load_config(
    config_path: Path,
    decision_model_name: str = "clef",
    flash_anchor_key: ActionKey = ("deepseek-flash", None),
    strong_anchor_key: ActionKey = ("claude-opus-5-5", "max"),
    env: Mapping[str, str] | None = None,
) -> LoadedConfig:
    """Load docs/config.yaml, expand env vars, and split decision model vs execution actions."""
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    try:
        raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config {path}: {exc}") from exc

    if not isinstance(raw_data, list) or not raw_data:
        raise ConfigError(f"Config {path} must be a non-empty YAML list")

    env_map: Mapping[str, str] = os.environ if env is None else env
    decision_model: DecisionModelConfig | None = None
    execution_actions: list[ExecutionAction] = []
    seen_keys: set[ActionKey] = set()

    for idx, entry in enumerate(raw_data):
        if not isinstance(entry, Mapping):
            raise ConfigError(f"Config entry #{idx} must be a mapping")

        raw_models = entry.get("llm_model")
        if not isinstance(raw_models, str) or not raw_models.strip():
            raise ConfigError(f"Config entry #{idx} missing valid 'llm_model'")

        raw_llm_type = entry.get("llm_type")
        if raw_llm_type not in _VALID_LLM_TYPES:
            raise ConfigError(
                f"Config entry #{idx} has unsupported llm_type={raw_llm_type!r}; "
                f"expected one of {_VALID_LLM_TYPES}"
            )
        llm_type: LlmType = raw_llm_type

        base_url = _expand_env(entry.get("llm_base_url"), "llm_base_url", env_map)
        auth_token = _expand_env(entry.get("llm_auth_token"), "llm_auth_token", env_map)
        endpoint_family = _derive_endpoint_family(base_url, llm_type)
        max_output_tokens = _parse_max_output_tokens(entry)

        model_ids = [part.strip() for part in raw_models.split(",")]
        if any(not model_id for model_id in model_ids):
            raise ConfigError(f"Config entry #{idx} contains empty model name in {raw_models!r}")

        for model_id in model_ids:
            if model_id == decision_model_name:
                if decision_model is not None:
                    raise ConfigError(f"Duplicate decision model {decision_model_name!r}")
                decision_model = DecisionModelConfig(
                    model_id=model_id,
                    base_url=base_url,
                    auth_token=auth_token,
                    llm_type=llm_type,
                )
                continue

            model_family = _derive_model_family(model_id)
            thinking_modes: tuple[ThinkingMode | None, ...] = (
                ("none", "max") if llm_type == "anthropic_message" else (None,)
            )
            for thinking in thinking_modes:
                key: ActionKey = (model_id, thinking)
                if key in seen_keys:
                    raise ConfigError(f"Duplicate execution action key: {key!r}")
                seen_keys.add(key)
                execution_actions.append(
                    ExecutionAction(
                        model_id=model_id,
                        thinking=thinking,
                        base_url=base_url,
                        auth_token=auth_token,
                        llm_type=llm_type,
                        max_output_tokens=max_output_tokens,
                        model_family=model_family,
                        endpoint_family=endpoint_family,
                    )
                )

    if decision_model is None:
        raise ConfigError(f"Decision model {decision_model_name!r} not found in {path}")

    by_key = {(action.model_id, action.thinking): action for action in execution_actions}
    flash_anchor = by_key.get(flash_anchor_key)
    if flash_anchor is None:
        raise ConfigError(f"flash_anchor {flash_anchor_key!r} not found in execution_actions")

    strong_anchor = by_key.get(strong_anchor_key)
    if strong_anchor is None:
        raise ConfigError(f"strong_anchor {strong_anchor_key!r} not found in execution_actions")

    return LoadedConfig(
        decision_model=decision_model,
        execution_actions=execution_actions,
        flash_anchor=flash_anchor,
        strong_anchor=strong_anchor,
        raw_entries_count=len(raw_data),
    )
