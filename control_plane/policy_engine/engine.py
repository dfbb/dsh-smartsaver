"""Cache-aware PolicyEngine with Fail-Closed guards, hysteresis, and bundle verification."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from control_plane.config_loader.loader import ActionKey, ExecutionAction, ThinkingMode
from control_plane.jev_client.client import QuestionSpec
from control_plane.policy_engine.cache_cost import (
    CacheControlConfig,
    CacheState,
    compute_switch_friction_usd,
    estimate_effective_cost,
    is_action_cache_warm,
    is_cache_ttl_active,
    is_cheaper_model,
)
from control_plane.jev_client.questions import load_frozen_questions

_DEFAULT_PRICING_TABLE: dict[str, dict[str, float]] = {
    "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
    "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0, "cache_write": 6.25},
    "claude-fable-5-2": {"in": 10.0, "cached_in": 0.2, "out": 40.0, "cache_write": 12.5},
    "claude-sonnet-5-5": {"in": 2.4, "cached_in": 0.2, "out": 10.0, "cache_write": 3.0},
    "gpt-6.2-astra": {"in": 8.0, "cached_in": 0.4, "out": 40.0, "cache_write": 8.0},
    "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0},
}


class RouteDecision(BaseModel):
    """Immutable routing decision emitted by PolicyEngine."""

    model_config = ConfigDict(frozen=True)

    selected_model: str
    thinking: Literal["none", "max"] | None
    fallback_chain: list[dict[str, str | None]]
    decision_reason: str
    cache_suppressed_downgrade: bool
    cache_break: bool
    expected_cost_usd: float
    selected_expected_loss: float
    policy_version: str = "mock"
    classifier_cost_usd: float = 0.0
    predicted_pass_probs: dict[str, float] = Field(default_factory=dict)


def encode_action_key(key: ActionKey) -> str:
    """Serialize ``(model_id, thinking)`` into a canonical string key."""
    model_id, thinking = key
    if thinking is None or (isinstance(thinking, float) and np.isnan(thinking)):
        return f"{model_id}|null"
    return f"{model_id}|{thinking}"


def decode_action_key(encoded: str) -> ActionKey:
    """Deserialize canonical ``model_id|thinking`` key into ``ActionKey``."""
    model_id, raw_thinking = encoded.rsplit("|", 1)
    if raw_thinking == "null":
        thinking: ThinkingMode | None = None
    elif raw_thinking in ("none", "max"):
        thinking = raw_thinking  # type: ignore[assignment]
    else:
        raise ValueError(f"Invalid encoded thinking mode {raw_thinking!r} in {encoded!r}")
    return (model_id, thinking)


def _canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_bundle_sha256(
    routing_policy_payload: Mapping[str, Any],
    questions_sha256: str,
    model_joblib_bytes: bytes,
) -> str:
    """Compute deterministic bundle checksum across policy JSON, questions hash, and model bytes."""
    policy_clean = {
        k: v
        for k, v in routing_policy_payload.items()
        if k not in {"bundle_sha256", "policy_version"}
    }
    model_sha = hashlib.sha256(model_joblib_bytes).hexdigest()
    digest_input = _canonical_json_bytes(
        {
            "routing_policy": policy_clean,
            "questions_sha256": questions_sha256,
            "model_joblib_sha256": model_sha,
        }
    )
    return hashlib.sha256(digest_input).hexdigest()


def features_from_probs(
    probs: Mapping[str, Mapping[str, float]],
    questions: Sequence[QuestionSpec],
) -> np.ndarray:
    """Extract ordered ``(1, D)`` feature array matching frozen ``questions`` order."""
    values: list[float] = []
    for q in questions:
        q_probs = probs.get(q.id)
        if not isinstance(q_probs, Mapping):
            raise KeyError(f"Missing probabilities for question {q.id!r}")
        for opt in q.options:
            if opt not in q_probs:
                raise KeyError(f"Missing option {opt!r} for question {q.id!r}")
            raw_val = q_probs[opt]
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(f"Invalid probability type for {q.id}.{opt}: {raw_val!r}")
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(f"Non-finite or out-of-range probability for {q.id}.{opt}: {val!r}")
            values.append(val)
    return np.asarray([values], dtype=np.float64)


def predict_policy_scores_matrix(
    model_payload: Mapping[str, Any],
    X: np.ndarray,
    *,
    query_groups: Sequence[str] | None = None,
) -> np.ndarray:
    """Predict ``(N, M)`` action pass probabilities ``s_hat_m(x)`` from a serialized model."""
    family = str(model_payload["family"])
    priors = np.asarray(model_payload["priors"], dtype=np.float64)
    n_rows = X.shape[0]
    n_actions = priors.shape[0]

    if family in ("sparse_tree_1_2", "shallow_tree_d4"):
        tree = model_payload["estimator"]
        leaf_posteriors: dict[int, np.ndarray] = model_payload["leaf_posteriors"]
        leaf_ids = tree.apply(X)
        out = np.empty((n_rows, n_actions), dtype=np.float64)
        for idx, lid in enumerate(leaf_ids):
            out[idx] = leaf_posteriors.get(int(lid), priors)
        return np.clip(out, 0.0, 1.0)

    if family == "cross_source_knn_12":
        scaler = model_payload["scaler"]
        Z_train = np.asarray(model_payload["Z_train"], dtype=np.float64)
        Y_train = np.asarray(model_payload["Y_train"], dtype=np.float64)
        train_groups = np.asarray(model_payload["train_groups"], dtype=object)
        k_neighbors = int(model_payload.get("k_neighbors", 12))
        prior_alpha = float(model_payload.get("prior_alpha", 4.0))
        dist_eps = float(model_payload.get("dist_eps", 0.1))

        Z_query = scaler.transform(X)
        # Vectorized squared distance -> Euclidean distance (n_rows, n_train)
        diff = Z_query[:, None, :] - Z_train[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2))

        out = np.empty((n_rows, n_actions), dtype=np.float64)
        obs_masks = ~np.isnan(Y_train)
        for i in range(n_rows):
            q_group = query_groups[i] if query_groups is not None else None
            group_ok = (train_groups != q_group) if q_group is not None else np.ones(len(train_groups), dtype=bool)
            for j in range(n_actions):
                valid = obs_masks[:, j] & group_ok
                if not np.any(valid):
                    out[i, j] = priors[j]
                    continue
                valid_dists = dists[i, valid]
                valid_y = Y_train[valid, j]
                if len(valid_dists) > k_neighbors:
                    top_idx = np.argpartition(valid_dists, k_neighbors - 1)[:k_neighbors]
                else:
                    top_idx = np.arange(len(valid_dists))
                weights = 1.0 / (valid_dists[top_idx] + dist_eps)
                out[i, j] = (np.sum(weights * valid_y[top_idx]) + prior_alpha * priors[j]) / (
                    np.sum(weights) + prior_alpha
                )
        return np.clip(out, 0.0, 1.0)

    if family == "l2_logreg":
        estimators: Sequence[Any] = model_payload["estimators"]
        out = np.empty((n_rows, n_actions), dtype=np.float64)
        for j, est in enumerate(estimators):
            if est is None:
                out[:, j] = priors[j]
            else:
                out[:, j] = est.predict_proba(X)[:, 1]
        return np.clip(out, 0.0, 1.0)

    raise ValueError(f"Unsupported policy family {family!r}")


def _resolve_default_pricing(pricing: Mapping[str, Mapping[str, float]] | None) -> dict[str, dict[str, float]]:
    if pricing is not None:
        return {str(k): {str(pk): float(pv) for pk, pv in v.items()} for k, v in pricing.items()}
    candidate_path = Path("data/pricing_table.json")
    if candidate_path.is_file():
        raw = json.loads(candidate_path.read_text(encoding="utf-8"))
        return {
            str(k): {str(pk): float(pv) for pk, pv in v.items()}
            for k, v in raw.items()
            if not str(k).startswith("_") and isinstance(v, Mapping)
        }
    return {k: dict(v) for k, v in _DEFAULT_PRICING_TABLE.items()}


def _build_fallback_chain(
    selected: ExecutionAction,
    ordered_candidates: Sequence[ExecutionAction],
    strong_anchor: ExecutionAction,
) -> list[dict[str, str | None]]:
    """Build ordered fallback chain of remaining candidates with strong_anchor guaranteed."""
    chain: list[dict[str, str | None]] = []
    seen: set[ActionKey] = {(selected.model_id, selected.thinking)}
    for cand in ordered_candidates:
        key: ActionKey = (cand.model_id, cand.thinking)
        if key in seen:
            continue
        seen.add(key)
        chain.append({"model_id": cand.model_id, "thinking": cand.thinking})

    anchor_key: ActionKey = (strong_anchor.model_id, strong_anchor.thinking)
    if anchor_key not in seen:
        chain.append({"model_id": strong_anchor.model_id, "thinking": strong_anchor.thinking})
    return chain


class PolicyEngine:
    """Cache-aware runtime routing policy engine supporting mock and frozen bundle modes."""

    def __init__(
        self,
        *,
        supported_actions: Sequence[ActionKey],
        cache_cfg: CacheControlConfig,
        pricing: Mapping[str, Mapping[str, float]],
        critical_question_ids: Sequence[str],
        proxy_penalties: Mapping[ActionKey, float] | None = None,
        expected_latencies: Mapping[ActionKey, float] | None = None,
        expected_task_costs: Mapping[ActionKey, float] | None = None,
        alias_table: Mapping[str, ActionKey] | None = None,
        classifier_cost_usd: float = 0.0002,
        rework_cost_usd: float | None = None,
        offline_rework_cost_usd: float = 100.0,
        policy_version: str = "mock",
        bundle_sha256: str | None = None,
        questions: Sequence[QuestionSpec] = (),
        model_payload: Mapping[str, Any] | None = None,
        mock_scores: Mapping[ActionKey, float] | None = None,
    ) -> None:
        self._supported_actions: list[ActionKey] = list(supported_actions)
        self._action_to_idx: dict[ActionKey, int] = {
            k: idx for idx, k in enumerate(self._supported_actions)
        }
        self.cache_cfg = cache_cfg
        self.pricing = _resolve_default_pricing(pricing)
        self.critical_question_ids = list(critical_question_ids)
        self.proxy_penalties: dict[ActionKey, float] = dict(proxy_penalties or {})
        self.expected_latencies: dict[ActionKey, float] = dict(expected_latencies or {})
        self.expected_task_costs: dict[ActionKey, float] = dict(expected_task_costs or {})
        self.alias_table: dict[str, ActionKey] = dict(alias_table or {})
        for alias_name, target_key in self.alias_table.items():
            if alias_name not in self.pricing and target_key[0] in self.pricing:
                self.pricing[alias_name] = dict(self.pricing[target_key[0]])
        self.classifier_cost_usd = float(classifier_cost_usd)
        self._rework_cost_usd = (
            float(rework_cost_usd)
            if rework_cost_usd is not None
            else float(cache_cfg.default_rework_cost_usd)
        )
        self.offline_rework_cost_usd = float(offline_rework_cost_usd)
        self.policy_version = str(policy_version)
        self.bundle_sha256: str | None = bundle_sha256
        self.questions: list[QuestionSpec] = list(questions)
        self._model_payload = model_payload
        self._mock_scores = dict(mock_scores) if mock_scores is not None else None

    @classmethod
    def from_mock_scores(
        cls,
        scores: Mapping[ActionKey, float],
        cache_cfg: CacheControlConfig = CacheControlConfig(),
        pricing: Mapping[str, Mapping[str, float]] | None = None,
        critical_question_ids: Sequence[str] | None = None,
        proxy_penalties: Mapping[ActionKey, float] | None = None,
        classifier_cost_usd: float = 0.0002,
        rework_cost_usd: float | None = None,
    ) -> PolicyEngine:
        """Create an in-memory PolicyEngine returning fixed ``s_hat`` scores per action."""
        if not scores:
            raise ValueError("scores must be non-empty")
        return cls(
            supported_actions=list(scores.keys()),
            cache_cfg=cache_cfg,
            pricing=_resolve_default_pricing(pricing),
            critical_question_ids=list(critical_question_ids or []),
            proxy_penalties=proxy_penalties,
            classifier_cost_usd=classifier_cost_usd,
            rework_cost_usd=rework_cost_usd,
            policy_version="mock",
            mock_scores=scores,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path,
        pricing: Mapping[str, Mapping[str, float]] | None = None,
        cache_cfg: CacheControlConfig | None = None,
    ) -> PolicyEngine:
        """Load and checksum-verify an immutable frozen policy bundle from disk."""
        bdir = Path(bundle_dir)
        policy_path = bdir / "routing_policy.json"
        questions_path = bdir / "questions.json"
        model_path = bdir / "model.joblib"
        manifest_path = bdir / "manifest.json"
        for req in (policy_path, questions_path, model_path, manifest_path):
            if not req.is_file():
                raise FileNotFoundError(f"Missing bundle artifact: {req}")

        questions, questions_sha = load_frozen_questions(questions_path)
        policy_raw = json.loads(policy_path.read_text(encoding="utf-8"))
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_bytes = model_path.read_bytes()

        policy_sha = policy_raw.get("bundle_sha256")
        manifest_sha = manifest_raw.get("bundle_sha256")
        if not isinstance(policy_sha, str) or not policy_sha.strip():
            raise ValueError("Bundle routing_policy.json missing non-empty bundle_sha256")
        if not isinstance(manifest_sha, str) or not manifest_sha.strip():
            raise ValueError("Bundle manifest.json missing non-empty bundle_sha256")
        if policy_sha != manifest_sha:
            raise ValueError("Bundle routing_policy.json and manifest.json bundle_sha256 mismatch")

        actual_sha = compute_bundle_sha256(policy_raw, questions_sha, model_bytes)
        if actual_sha != policy_sha:
            raise ValueError(
                f"Bundle checksum mismatch: expected {policy_sha}, got {actual_sha}"
            )

        model_payload = joblib.load(model_path)
        supported_actions = [decode_action_key(k) for k in policy_raw["active_actions"]]
        proxy_penalties = {
            decode_action_key(k): float(v)
            for k, v in policy_raw.get("proxy_penalties", {}).items()
        }
        expected_latencies = {
            decode_action_key(k): float(v)
            for k, v in policy_raw.get("expected_latencies_sec", {}).items()
        }
        expected_task_costs = {
            decode_action_key(k): float(v)
            for k, v in policy_raw.get("expected_task_costs_usd", {}).items()
        }
        alias_table = {
            str(alias): decode_action_key(target)
            for alias, target in policy_raw.get("alias_table", {}).items()
        }
        effective_cfg = (
            cache_cfg
            if cache_cfg is not None
            else CacheControlConfig(**policy_raw.get("cache_control_config", {}))
        )
        effective_pricing = _resolve_default_pricing(pricing or policy_raw.get("pricing_table"))

        return cls(
            supported_actions=supported_actions,
            cache_cfg=effective_cfg,
            pricing=effective_pricing,
            critical_question_ids=list(policy_raw.get("critical_question_ids", [])),
            proxy_penalties=proxy_penalties,
            expected_latencies=expected_latencies,
            expected_task_costs=expected_task_costs,
            alias_table=alias_table,
            classifier_cost_usd=float(policy_raw.get("classifier_cost_usd", 0.0002)),
            rework_cost_usd=effective_cfg.default_rework_cost_usd,
            offline_rework_cost_usd=float(policy_raw.get("offline_rework_cost_usd", 100.0)),
            policy_version=str(policy_raw.get("policy_version", bdir.name)),
            bundle_sha256=actual_sha,
            questions=questions,
            model_payload=model_payload,
        )

    def predict_action_scores(
        self,
        probs: Mapping[str, Mapping[str, float]],
        *,
        query_group: str | None = None,
    ) -> dict[ActionKey, float]:
        """Predict smoothed pass probabilities ``s_hat_m(x)`` for all supported actions."""
        if self._mock_scores is not None:
            return dict(self._mock_scores)
        assert self._model_payload is not None
        X = features_from_probs(probs, self.questions)
        groups = [query_group] if query_group is not None else None
        preds = predict_policy_scores_matrix(self._model_payload, X, query_groups=groups)[0]
        return {
            action_key: float(preds[idx])
            for idx, action_key in enumerate(self._supported_actions)
        }

    def _validate_probs_payload(self, probs: Mapping[str, Mapping[str, float]]) -> str | None:
        if not isinstance(probs, Mapping):
            return "fail_closed_invalid_probs"
        for qid, q_probs in probs.items():
            if not isinstance(q_probs, Mapping) or not q_probs:
                return "fail_closed_invalid_probs"
            for raw_val in q_probs.values():
                if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                    return "fail_closed_invalid_probs"
                val = float(raw_val)
                if not math.isfinite(val) or val < 0.0 or val > 1.0:
                    return "fail_closed_invalid_probs"

        if self._has_critical_unclear(probs):
            return "fail_closed_unclear"

        for q in self.questions:
            q_probs = probs.get(q.id)
            if not isinstance(q_probs, Mapping) or any(opt not in q_probs for opt in q.options):
                return "fail_closed_missing_question"
        return None

    def _has_critical_unclear(self, probs: Mapping[str, Mapping[str, float]]) -> bool:
        for qid in self.critical_question_ids:
            q_probs = probs.get(qid)
            if not isinstance(q_probs, Mapping) or not q_probs:
                return True
            if "unclear" not in q_probs:
                return True
            unclear_p = float(q_probs["unclear"])
            if not math.isfinite(unclear_p) or unclear_p >= self.cache_cfg.critical_unclear_threshold:
                return True
            best_opt = max(q_probs.items(), key=lambda item: (float(item[1]), item[0] == "unclear"))[0]
            if best_opt == "unclear":
                return True
        return False

    def _resolve_eligible_candidates(
        self, candidates: Sequence[ExecutionAction]
    ) -> list[tuple[ExecutionAction, ActionKey]]:
        eligible: list[tuple[ExecutionAction, ActionKey]] = []
        seen_actions: set[ActionKey] = set()
        for cand in candidates:
            raw_key: ActionKey = (cand.model_id, cand.thinking)
            if raw_key in seen_actions:
                continue
            if raw_key in self._action_to_idx:
                seen_actions.add(raw_key)
                eligible.append((cand, raw_key))
                continue
            alias_key = self.alias_table.get(cand.model_id)
            if alias_key is not None and alias_key in self._action_to_idx:
                seen_actions.add(raw_key)
                eligible.append((cand, alias_key))
        return eligible

    def _fail_closed_decision(
        self,
        *,
        reason: str,
        candidates: Sequence[ExecutionAction],
        cache_state: CacheState,
        strong_anchor: ExecutionAction,
        expected_output_tokens: int,
        task_cost_overrides: Mapping[ActionKey, float] | None,
        rework_total: float,
    ) -> RouteDecision:
        anchor_key: ActionKey = (strong_anchor.model_id, strong_anchor.thinking)
        if task_cost_overrides is not None and anchor_key in task_cost_overrides:
            anchor_cost = float(task_cost_overrides[anchor_key])
            anchor_warm = False
        else:
            anchor_cost, anchor_warm = estimate_effective_cost(
                strong_anchor,
                cache_state,
                self.pricing,
                self.cache_cfg,
                expected_output_tokens=expected_output_tokens,
            )
        sticky_active = is_cache_ttl_active(cache_state)
        cache_break = bool(sticky_active and not anchor_warm)
        selected_loss = self.classifier_cost_usd + anchor_cost + 0.5 * rework_total
        return RouteDecision(
            selected_model=strong_anchor.model_id,
            thinking=strong_anchor.thinking,
            fallback_chain=_build_fallback_chain(strong_anchor, candidates, strong_anchor),
            decision_reason=reason,
            cache_suppressed_downgrade=False,
            cache_break=cache_break,
            expected_cost_usd=float(anchor_cost),
            selected_expected_loss=float(selected_loss),
            policy_version=self.policy_version,
            classifier_cost_usd=self.classifier_cost_usd,
        )

    def choose(
        self,
        probs: Mapping[str, Mapping[str, float]],
        candidates: Sequence[ExecutionAction],
        cache_state: CacheState,
        strong_anchor: ExecutionAction,
        *,
        expected_output_tokens: int = 1000,
        task_cost_overrides: Mapping[ActionKey, float] | None = None,
        rework_cost_override: float | None = None,
        query_group: str | None = None,
    ) -> RouteDecision:
        """Select optimal ``(model, thinking)`` considering cache cost, hysteresis, and guards."""
        rework_total = (
            float(rework_cost_override)
            if rework_cost_override is not None
            else self._rework_cost_usd
        )

        # 1. Validate finite probability bounds & critical question "unclear" -> Fail-Closed.
        fail_reason = self._validate_probs_payload(probs)
        if fail_reason is not None:
            return self._fail_closed_decision(
                reason=fail_reason,
                candidates=candidates,
                cache_state=cache_state,
                strong_anchor=strong_anchor,
                expected_output_tokens=expected_output_tokens,
                task_cost_overrides=task_cost_overrides,
                rework_total=rework_total,
            )

        # 2. Candidate filtering with alias table -> Fail-Closed if empty.
        eligible = self._resolve_eligible_candidates(candidates)
        if not eligible:
            return self._fail_closed_decision(
                reason="fail_closed_no_candidates",
                candidates=candidates,
                cache_state=cache_state,
                strong_anchor=strong_anchor,
                expected_output_tokens=expected_output_tokens,
                task_cost_overrides=task_cost_overrides,
                rework_total=rework_total,
            )

        # 3. Predict action pass probabilities s_hat_m(x).
        try:
            s_hat_map = self.predict_action_scores(probs, query_group=query_group)
        except KeyError:
            return self._fail_closed_decision(
                reason="fail_closed_missing_question",
                candidates=candidates,
                cache_state=cache_state,
                strong_anchor=strong_anchor,
                expected_output_tokens=expected_output_tokens,
                task_cost_overrides=task_cost_overrides,
                rework_total=rework_total,
            )
        except ValueError:
            return self._fail_closed_decision(
                reason="fail_closed_invalid_probs",
                candidates=candidates,
                cache_state=cache_state,
                strong_anchor=strong_anchor,
                expected_output_tokens=expected_output_tokens,
                task_cost_overrides=task_cost_overrides,
                rework_total=rework_total,
            )

        # 4. Evaluate cache-aware expected loss and context-free cold baseline loss.
        cold_state = CacheState(
            sticky_model=None,
            sticky_thinking=None,
            sticky_model_family=None,
            sticky_endpoint_family=None,
            prefix_tokens=cache_state.prefix_tokens,
            expected_new_tokens=cache_state.expected_new_tokens,
            seconds_since_last_turn=float("inf"),
            cache_ttl_sec=cache_state.cache_ttl_sec,
        )

        metrics_by_key: dict[ActionKey, dict[str, Any]] = {}
        sticky_action: ExecutionAction | None = None
        sticky_key: ActionKey | None = None
        exact_sticky_key: tuple[str, str | None] | None = (
            (cache_state.sticky_model, cache_state.sticky_thinking)
            if cache_state.sticky_model is not None
            else None
        )

        for cand, policy_key in eligible:
            cand_key: ActionKey = (cand.model_id, cand.thinking)
            s_hat = float(s_hat_map[policy_key])
            delta_proxy = float(self.proxy_penalties.get(policy_key, 0.0))
            lat_sec = float(self.expected_latencies.get(policy_key, 0.0))

            if task_cost_overrides is not None and policy_key in task_cost_overrides:
                eff_cost = float(task_cost_overrides[policy_key])
                cold_cost = eff_cost
                is_warm = False
            else:
                eff_cost, is_warm = estimate_effective_cost(
                    cand,
                    cache_state,
                    self.pricing,
                    self.cache_cfg,
                    expected_output_tokens=expected_output_tokens,
                )
                cold_cost, _ = estimate_effective_cost(
                    cand,
                    cold_state,
                    self.pricing,
                    self.cache_cfg,
                    expected_output_tokens=expected_output_tokens,
                )

            switch_friction = (
                0.0
                if task_cost_overrides is not None
                else compute_switch_friction_usd(cand, cache_state, self.cache_cfg)
            )
            failure_penalty = (1.0 - s_hat) * rework_total
            lat_penalty = self.cache_cfg.default_latency_weight * lat_sec
            exec_loss = eff_cost + failure_penalty + delta_proxy + lat_penalty + switch_friction
            total_loss = self.classifier_cost_usd + exec_loss
            cold_exec_loss = cold_cost + failure_penalty + delta_proxy + lat_penalty

            metrics_by_key[cand_key] = {
                "action": cand,
                "policy_key": policy_key,
                "s_hat": s_hat,
                "eff_cost": eff_cost,
                "is_warm": is_warm,
                "exec_loss": exec_loss,
                "total_loss": total_loss,
                "cold_exec_loss": cold_exec_loss,
            }
            if is_warm:
                if exact_sticky_key is not None and cand_key == exact_sticky_key:
                    sticky_action = cand
                    sticky_key = cand_key
                elif sticky_key is None:
                    sticky_action = cand
                    sticky_key = cand_key

        ranked_keys = sorted(
            metrics_by_key.keys(),
            key=lambda k: (
                metrics_by_key[k]["total_loss"],
                metrics_by_key[k]["eff_cost"],
                k[0],
                k[1] or "",
            ),
        )
        cold_best_key = min(
            metrics_by_key.keys(),
            key=lambda k: (metrics_by_key[k]["cold_exec_loss"], k[0], k[1] or ""),
        )

        best_key = ranked_keys[0]
        chosen_key = best_key
        cache_suppressed_downgrade = False
        decision_reason = "min_expected_loss"

        # 5. Enforce Warm-Cache Downgrade Suppression (>16K) and Hysteresis Guard.
        if sticky_key is not None and sticky_action is not None and task_cost_overrides is None:
            sticky_m = metrics_by_key[sticky_key]
            best_m = metrics_by_key[best_key]
            if best_key != sticky_key:
                is_downgrade = is_cheaper_model(
                    best_key[0], sticky_key[0], self.pricing
                )
                abs_savings = float(sticky_m["exec_loss"] - best_m["exec_loss"])
                rel_savings = abs_savings / max(float(sticky_m["exec_loss"]), 1e-9)
                passes_hysteresis = (
                    rel_savings >= self.cache_cfg.hysteresis_rel_margin
                    and abs_savings >= self.cache_cfg.hysteresis_abs_usd
                )
                if is_downgrade and cache_state.prefix_tokens > self.cache_cfg.downgrade_suppress_tokens:
                    cost_override = float(sticky_m["eff_cost"]) > float(best_m["eff_cost"])
                    if not (cost_override and passes_hysteresis):
                        chosen_key = sticky_key
                        cache_suppressed_downgrade = True
                        decision_reason = "warm_cache_downgrade_suppressed"
                elif not passes_hysteresis:
                    chosen_key = sticky_key
                    cache_suppressed_downgrade = bool(is_downgrade)
                    decision_reason = "hysteresis_guard_hold"
            else:
                if (
                    cold_best_key != sticky_key
                    and cache_state.prefix_tokens > 0
                    and is_cheaper_model(cold_best_key[0], sticky_key[0], self.pricing)
                ):
                    cache_suppressed_downgrade = True
                    decision_reason = "warm_cache_downgrade_suppressed"

        chosen_m = metrics_by_key[chosen_key]
        chosen_action: ExecutionAction = chosen_m["action"]
        sticky_was_active = is_cache_ttl_active(cache_state)
        chosen_is_warm = (
            bool(chosen_m["is_warm"])
            if task_cost_overrides is None
            else False
        )
        cache_break = bool(sticky_was_active and not chosen_is_warm)

        ordered_actions = [metrics_by_key[k]["action"] for k in ranked_keys]
        fallback_chain = _build_fallback_chain(chosen_action, ordered_actions, strong_anchor)
        predicted_pass_probs = {
            encode_action_key(k): round(float(m["s_hat"]), 6)
            for k, m in metrics_by_key.items()
        }

        return RouteDecision(
            selected_model=chosen_action.model_id,
            thinking=chosen_action.thinking,
            fallback_chain=fallback_chain,
            decision_reason=decision_reason,
            cache_suppressed_downgrade=cache_suppressed_downgrade,
            cache_break=cache_break,
            expected_cost_usd=float(chosen_m["eff_cost"]),
            selected_expected_loss=float(chosen_m["total_loss"]),
            policy_version=self.policy_version,
            classifier_cost_usd=self.classifier_cost_usd,
            predicted_pass_probs=predicted_pass_probs,
        )
