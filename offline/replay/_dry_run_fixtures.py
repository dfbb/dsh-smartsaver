"""Compact deterministic fixtures and prefix-stateful mocks for dry-run & simulated drills."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from control_plane.config_loader.loader import ExecutionAction
from control_plane.jev_client.client import DecisionResult, QuestionSpec
from control_plane.jev_client.questions import compute_questions_sha256
from control_plane.policy_engine.engine import compute_bundle_sha256
from offline.ingest.pipeline import build_unified_dataset
from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl
from offline.replay.harness import ReplayTask
from offline.replay.multi_protocol_client import LLMCallResult, ToolCall

DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "claude-fable-5-2": {"in": 10.0, "cached_in": 0.2, "out": 40.0, "cache_write": 12.5},
    "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0, "cache_write": 6.25},
    "claude-sonnet-5-5": {"in": 2.4, "cached_in": 0.2, "out": 10.0, "cache_write": 3.0},
    "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
    "gpt-6.2-astra": {"in": 8.0, "cached_in": 0.4, "out": 40.0, "cache_write": 8.0},
    "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0},
}

DEFAULT_CONFIG_YAML = """
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${DEEPSEEK_TOKEN}
  llm_type: openai_completion
  max_output_tokens: 393216
- llm_model: claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: ${CLAUDE_TOKEN}
  llm_type: anthropic_message
- llm_model: gpt-6.2-astra,gpt-6.2-sol
  llm_base_url: https://sudocode.run
  llm_auth_token: ${GPT_TOKEN}
  llm_type: openai_completion
- llm_model: clef
  llm_base_url: ${CLOUDFLARE_AI_URL}
  llm_auth_token: ${CLOUDFLARE_TOKEN}
  llm_type: openai_response
""".lstrip()

_SIM_TASK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "dry_app",
        "tier": "easy",
        "marker": "dry_app.py",
        "files": {"dry_app.py": "def solve(x: int) -> int:\n    return x * 2 + 1\n"},
        "buggy_files": {"dry_app.py": "def solve(x: int) -> int:\n    return 0\n"},
    },
    {
        "key": "dry_hard",
        "tier": "hard",
        "marker": "dry_hard.py",
        "files": {"dry_hard.py": "def solve_hard(xs: list[int]) -> int:\n    return sum(v * v for v in xs)\n"},
        "buggy_files": {"dry_hard.py": "def solve_hard(xs: list[int]) -> int:\n    return 0\n"},
    },
)


def _compute_token_cost_usd(
    model_id: str,
    uncached_in: int,
    cached_in: int,
    cache_write: int,
    output_tokens: int,
    pricing: Mapping[str, Mapping[str, float]],
) -> float:
    rates = pricing.get(
        model_id,
        DEFAULT_PRICING.get(model_id, {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0}),
    )
    return (
        uncached_in * float(rates.get("in", 0.0))
        + cached_in * float(rates.get("cached_in", 0.0))
        + cache_write * float(rates.get("cache_write", rates.get("in", 0.0)))
        + output_tokens * float(rates.get("out", 0.0))
    ) / 1_000_000.0


def _estimate_prefix_tokens(system: str | None, messages: Sequence[Mapping[str, Any]]) -> int:
    """Deterministic prompt-token estimate proportional to system + serialized messages."""
    base = 1200 if system else 400
    msg_chars = sum(len(json.dumps(m, sort_keys=True, ensure_ascii=False)) for m in messages)
    return base + max(120, msg_chars // 2)


def _prefix_digest(system: str | None, messages: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        {"system": system or "", "messages": list(messages)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class PrefixStatefulMockLLM:
    """Prefix-cache-stateful deterministic mock LLM for dry-run and simulated replay."""

    def __init__(self, pricing: Mapping[str, Mapping[str, float]] | None = None) -> None:
        self._pricing = dict(pricing or DEFAULT_PRICING)
        # Keyed strictly by (model_id, endpoint_family, prefix_sha256) -> cached token count.
        self._prefix_cache: dict[tuple[str, str, str], int] = {}

    @staticmethod
    def _match_spec(prompt_text: str) -> dict[str, Any] | None:
        for spec in _SIM_TASK_SPECS:
            if spec["marker"] in prompt_text:
                return spec
        return None

    def _lookup_and_update_prefix_cache(
        self,
        action: ExecutionAction,
        system: str | None,
        messages: Sequence[Mapping[str, Any]],
        assistant_msg: Mapping[str, Any] | None,
    ) -> tuple[int, int, int]:
        total_in = _estimate_prefix_tokens(system, messages)
        cached_in = 0
        # Only prefixes ending before the newest trailing message (len >= 2) can hit warm KV cache.
        for end_idx in range(len(messages) - 1, 1, -1):
            key = (
                action.model_id,
                action.endpoint_family,
                _prefix_digest(system, messages[:end_idx]),
            )
            hit_tok = self._prefix_cache.get(key)
            if hit_tok is not None:
                cached_in = min(total_in, hit_tok)
                break

        uncached_in = max(0, total_in - cached_in)
        cache_write = uncached_in if cached_in == 0 else max(0, uncached_in // 2)

        if assistant_msg is not None:
            extended = [*messages, assistant_msg]
            self._prefix_cache[
                (action.model_id, action.endpoint_family, _prefix_digest(system, extended))
            ] = _estimate_prefix_tokens(system, extended)
        return total_in, cached_in, cache_write

    def complete(
        self,
        action: ExecutionAction,
        messages: Sequence[Mapping[str, Any]],
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Mapping[str, Any] | None = None,
    ) -> LLMCallResult:
        if system and "Judge System Prompt" in system:
            user_txt = str(messages[0].get("content", "")) if messages else ""
            spec = self._match_spec(user_txt)
            is_hard = (spec is not None and spec["tier"] == "hard") or (
                "design" in user_txt.lower() or "solve_hard" in user_txt.lower()
            )
            verdict = {
                "tier": "smart" if is_hard else "fast",
                "confidence": 0.90,
                "reason": "hard architecture" if is_hard else "routine implementation",
                "orchestrate": False,
            }
            out_tok = 28
            cost = _compute_token_cost_usd(action.model_id, 450, 0, 0, out_tok, self._pricing)
            return LLMCallResult(
                text=json.dumps(verdict),
                tool_calls=[],
                input_tokens=450,
                cached_tokens=0,
                cache_write_tokens=0,
                output_tokens=out_tok,
                cost_usd=round(cost, 8),
                latency_ms=45.0,
                raw_content_blocks=[{"type": "text", "text": json.dumps(verdict)}],
            )

        user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        n_users = len(user_indices)
        last_user_idx = user_indices[-1] if user_indices else -1
        has_tool_since_last_user = any(
            m.get("role") == "tool" for m in messages[last_user_idx + 1 :]
        )
        first_prompt = str(messages[user_indices[0]].get("content", "")) if user_indices else ""
        spec = self._match_spec(first_prompt)
        lat_by_model = {
            "claude-opus-5-5": 350.0,
            "gpt-6.2-sol": 210.0,
            "deepseek-flash": 115.0,
        }
        latency_ms = lat_by_model.get(action.model_id, 220.0)

        if has_tool_since_last_user or spec is None:
            txt = f"Completed turn {n_users}"
            blocks = (
                [{"type": "thinking", "thinking": "verified", "signature": "sig-ok"}, {"type": "text", "text": txt}]
                if action.llm_type == "anthropic_message"
                else [{"type": "text", "text": txt}]
            )
            assistant_hist = (
                {"role": "assistant", "content": blocks}
                if action.llm_type == "anthropic_message"
                else {"role": "assistant", "content": txt}
            )
            total_in, cached_in, cache_write = self._lookup_and_update_prefix_cache(
                action, system, messages, assistant_hist
            )
            out_tok = 160
            uncached_only = max(0, total_in - cached_in - cache_write)
            cost = _compute_token_cost_usd(
                action.model_id, uncached_only, cached_in, cache_write, out_tok, self._pricing
            )
            return LLMCallResult(
                text=txt,
                tool_calls=[],
                input_tokens=total_in,
                cached_tokens=cached_in,
                cache_write_tokens=cache_write,
                output_tokens=out_tok,
                cost_usd=round(cost, 8),
                latency_ms=latency_ms,
                raw_content_blocks=blocks,
            )

        should_fail = action.model_id == "deepseek-flash" and spec["tier"] == "hard"
        target_map = spec["buggy_files"] if should_fail else spec["files"]
        tool_calls = [
            ToolCall(
                id=f"tc_{spec['key']}_t{n_users}_{idx}",
                name="write_file",
                arguments={"path": rel_path, "content": content},
            )
            for idx, (rel_path, content) in enumerate(sorted(target_map.items()))
        ]
        blocks = []
        if action.llm_type == "anthropic_message":
            blocks.append({"type": "thinking", "thinking": "plan", "signature": f"sig-{n_users}"})
        for tc in tool_calls:
            blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})

        if action.llm_type == "anthropic_message":
            assistant_hist = {"role": "assistant", "content": blocks}
        else:
            assistant_hist = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in tool_calls
                ],
            }

        total_in, cached_in, cache_write = self._lookup_and_update_prefix_cache(
            action, system, messages, assistant_hist
        )
        out_tok = 720
        uncached_only = max(0, total_in - cached_in - cache_write)
        cost = _compute_token_cost_usd(
            action.model_id, uncached_only, cached_in, cache_write, out_tok, self._pricing
        )
        return LLMCallResult(
            text="",
            tool_calls=tool_calls,
            input_tokens=total_in,
            cached_tokens=cached_in,
            cache_write_tokens=cache_write,
            output_tokens=out_tok,
            cost_usd=round(cost, 8),
            latency_ms=latency_ms,
            raw_content_blocks=blocks,
        )


class DryRunJevClient:
    """In-process deterministic Clef stand-in for dry-run and simulated replay drills."""

    def __init__(self, cost_per_call_usd: float = 0.0002) -> None:
        self.cost_per_call_usd = cost_per_call_usd
        self.redact_enabled = True
        self.calls: int = 0

    async def classify_once(
        self, packet_text: str, questions: list[QuestionSpec]
    ) -> DecisionResult:
        self.calls += 1
        lowered = packet_text.lower()
        is_hard = ("dry_hard.py" in lowered) or ("solve_hard" in lowered) or ("architecture" in lowered)
        probs: dict[str, dict[str, float]] = {}
        for q in questions:
            if q.id == "requires_consulting_auxiliary_disk_docs":
                probs[q.id] = (
                    {"yes": 0.05, "no": 0.90, "unclear": 0.05}
                    if is_hard
                    else {"yes": 0.35, "no": 0.60, "unclear": 0.05}
                )
            elif q.id == "q_arch":
                probs[q.id] = (
                    {"yes": 0.90, "no": 0.07, "unclear": 0.03}
                    if is_hard
                    else {"yes": 0.08, "no": 0.89, "unclear": 0.03}
                )
            else:
                probs[q.id] = {"yes": 0.15, "no": 0.80, "unclear": 0.05}
        return DecisionResult(
            probabilities=probs,
            latency_ms=1.5,
            classifier_cost_usd=self.cost_per_call_usd,
            raw_question_count=len(questions),
        )


def build_mock_simulation_tasks() -> list[ReplayTask]:
    """Return compact multi-turn coding tasks with real sandbox verify_cmd checks."""
    return [
        ReplayTask(
            task_id="dry_easy_01",
            setup_files={"dry_app.py": "def solve(x: int) -> int:\n    return x\n"},
            user_turns=[
                "Implement dry_app.py:solve(x) returning 2*x + 1.",
                "Ensure dry_app.py handles negative inputs properly.",
            ],
            verify_cmd="python3 -c 'import dry_app; assert dry_app.solve(3) == 7 and dry_app.solve(-2) == -3'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_easy_02",
            setup_files={"dry_app.py": "def solve(x: int) -> int:\n    return 0\n"},
            user_turns=[
                "Update dry_app.py:solve(x) to compute 2*x + 1.",
                "Verify dry_app.py works on zero as well.",
            ],
            verify_cmd="python3 -c 'import dry_app; assert dry_app.solve(0) == 1 and dry_app.solve(10) == 21'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_easy_03",
            setup_files={"dry_app.py": "def solve(x: int) -> int:\n    return -1\n"},
            user_turns=[
                "Fix dry_app.py:solve(x) to return 2*x + 1.",
                "Check dry_app.py for large integer inputs.",
            ],
            verify_cmd="python3 -c 'import dry_app; assert dry_app.solve(50) == 101'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_easy_04",
            setup_files={"dry_app.py": "def solve(x: int) -> int:\n    return 1\n"},
            user_turns=[
                "Refactor dry_app.py:solve(x) to compute 2*x + 1 cleanly.",
                "Confirm dry_app.py handles x=-1.",
            ],
            verify_cmd="python3 -c 'import dry_app; assert dry_app.solve(-1) == -1 and dry_app.solve(7) == 15'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_hard_01",
            setup_files={"dry_hard.py": "def solve_hard(xs):\n    return 0\n"},
            user_turns=[
                "Design dry_hard.py:solve_hard(xs) computing sum of squares for integer lists.",
                "Finalize dry_hard.py for empty lists and negative elements.",
            ],
            verify_cmd="python3 -c 'import dry_hard; assert dry_hard.solve_hard([]) == 0 and dry_hard.solve_hard([-2, 3]) == 13'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_hard_02",
            setup_files={"dry_hard.py": "def solve_hard(xs):\n    return 0\n"},
            user_turns=[
                "Implement dry_hard.py:solve_hard(xs) summing squared values.",
                "Verify dry_hard.py handles large values deterministically.",
            ],
            verify_cmd="python3 -c 'import dry_hard; assert dry_hard.solve_hard([4, 5]) == 41'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
    ]


def write_synthetic_bundle(
    bundle_dir: Path,
    *,
    policy_version: str,
    questions: list[QuestionSpec],
    mode: Literal["always_strong", "adaptive_good", "always_flash_bad"],
    pricing: Mapping[str, Mapping[str, float]],
) -> str:
    """Create a checksum-verified synthetic policy bundle inside ``bundle_dir``."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    q_sha = compute_questions_sha256(questions)
    (bundle_dir / "questions.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "questions": [q.model_dump() for q in questions],
                "questions_sha256": q_sha,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    n_features = sum(len(q.options) for q in questions)
    X = np.zeros((10, n_features), dtype=np.float64)
    X[:5, 0] = 0.90
    X[5:, 0] = 0.08
    y = np.array([1] * 5 + [0] * 5, dtype=int)
    tree = DecisionTreeClassifier(max_depth=1, random_state=7).fit(X, y)
    hard_leaf = int(tree.apply(X[:1])[0])
    easy_leaf = int(tree.apply(X[5:6])[0])

    if mode == "always_strong":
        post = {hard_leaf: np.array([0.99, 0.05]), easy_leaf: np.array([0.99, 0.05])}
    elif mode == "always_flash_bad":
        post = {hard_leaf: np.array([0.05, 0.99]), easy_leaf: np.array([0.05, 0.99])}
    else:
        post = {hard_leaf: np.array([0.99, 0.05]), easy_leaf: np.array([0.99, 0.99])}

    model_path = bundle_dir / "model.joblib"
    joblib.dump(
        {
            "family": "sparse_tree_1_2",
            "estimator": tree,
            "leaf_posteriors": post,
            "priors": np.array([0.99, 0.50], dtype=np.float64),
        },
        model_path,
        compress=0,
    )
    policy_doc: dict[str, Any] = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "winner_family": "sparse_tree_1_2",
        "active_actions": ["claude-opus-5-5|max", "deepseek-flash|null"],
        "strong_anchor_action": "claude-opus-5-5|max",
        "flash_anchor_action": "deepseek-flash|null",
        "critical_question_ids": [questions[0].id],
        "proxy_penalties": {},
        "alias_table": {},
        "expected_task_costs_usd": {"claude-opus-5-5|max": 15.0, "deepseek-flash|null": 0.25},
        "expected_latencies_sec": {"claude-opus-5-5|max": 90.0, "deepseek-flash|null": 20.0},
        "classifier_cost_usd": 0.0002,
        "offline_rework_cost_usd": 60.0,
        "cache_control_config": {},
        "pricing_table": dict(pricing),
        "questions_sha256": q_sha,
    }
    bundle_sha = compute_bundle_sha256(policy_doc, q_sha, model_path.read_bytes())
    policy_doc["bundle_sha256"] = bundle_sha
    (bundle_dir / "routing_policy.json").write_text(
        json.dumps(policy_doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "policy_version": policy_version,
                "bundle_sha256": bundle_sha,
                "questions_sha256": q_sha,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return bundle_sha


def build_dry_run_fixtures(drill_dir: Path) -> dict[str, Any]:
    """Build compact synthetic dataset, bundles, and replay tasks inside ``drill_dir``."""
    norm_dir = drill_dir / "normalized"
    sources = ("terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open")
    records: list[NormalizedBenchmarkRecord] = []
    task_meta: list[tuple[str, bool]] = []
    for idx in range(60):
        grp_idx = idx % 20
        src = sources[grp_idx % len(sources)]
        gkey = f"{src}:grp-{grp_idx}"
        tid = f"dry-task-{idx:03d}"
        is_hard = (grp_idx % 2) == 1
        task_meta.append((tid, is_hard))
        txt = f"Hard architectural concurrency migration {tid}" if is_hard else f"Simple typo fix {tid}"
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=txt,
                raw_model_id="raw_ds",
                harness="cli",
                trial_id="t1",
                passed=not is_hard,
                failure_type="value_correct" if not is_hard else "other",
                cost_usd=0.25,
                latency_sec=15.0,
            )
        )
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=txt,
                raw_model_id="raw_opus",
                harness="cli",
                thinking="max",
                trial_id="t1",
                passed=True,
                failure_type="value_correct",
                cost_usd=15.0,
                latency_sec=80.0,
            )
        )
    for src in sources:
        write_normalized_jsonl(
            [r for r in records if r.source_benchmark == src],
            norm_dir / f"{src}.jsonl",
        )

    pricing = {k: DEFAULT_PRICING[k] for k in ("deepseek-flash", "claude-opus-5-5", "gpt-6.2-sol")}
    pricing_path = drill_dir / "pricing_table.json"
    pricing_path.write_text(json.dumps(pricing), encoding="utf-8")

    mapping_path = drill_dir / "model_mapping.json"
    mapping_path.write_text(
        json.dumps(
            {
                "raw_ds": {"canonical_model_id": "deepseek-flash", "thinking": None, "is_proxy": False, "proxy_penalty_usd": 0.0},
                "raw_opus": {"canonical_model_id": "claude-opus-5-5", "thinking": "max", "is_proxy": False, "proxy_penalty_usd": 0.0},
            }
        ),
        encoding="utf-8",
    )

    res_pq = drill_dir / "benchmark_results.parquet"
    mf_path = drill_dir / "dataset_split_manifest.json"
    build_unified_dataset(norm_dir, pricing_path, mapping_path, res_pq, mf_path, seed=17)

    questions = [
        QuestionSpec(
            id="q_arch",
            prompt="Does this task require multi-module architectural changes?",
            options=["yes", "no", "unclear"],
        ),
        QuestionSpec(
            id="q_style",
            prompt="Does this task specify strict output formatting rules?",
            options=["yes", "no", "unclear"],
        ),
    ]
    feat_rows = [
        {
            "task_id": tid,
            "q__q_arch__yes": 0.90 if is_hard else 0.08,
            "q__q_arch__no": 0.07 if is_hard else 0.89,
            "q__q_arch__unclear": 0.03,
            "q__q_style__yes": 0.20,
            "q__q_style__no": 0.75,
            "q__q_style__unclear": 0.05,
        }
        for tid, is_hard in task_meta
    ]
    feat_pq = drill_dir / "clef_features.parquet"
    pd.DataFrame(feat_rows).to_parquet(feat_pq, index=False)

    reg_dir = drill_dir / "registry"
    write_synthetic_bundle(
        reg_dir / "v0_baseline", policy_version="v0_baseline", questions=questions, mode="always_strong", pricing=pricing
    )
    write_synthetic_bundle(
        reg_dir / "v1", policy_version="v1", questions=questions, mode="adaptive_good", pricing=pricing
    )
    v_bad_sha = write_synthetic_bundle(
        reg_dir / "v_bad", policy_version="v_bad", questions=questions, mode="always_flash_bad", pricing=pricing
    )

    judge_preds = {
        tid: {
            "tier": "smart" if is_hard else "fast",
            "confidence": 0.90,
            "source": "llm",
            "cost_usd": 0.0001,
        }
        for tid, is_hard in task_meta
    }
    return {
        "registry_dir": reg_dir,
        "base_dir": reg_dir / "v0_baseline",
        "cand_dir": reg_dir / "v1",
        "bad_dir": reg_dir / "v_bad",
        "bad_sha": v_bad_sha,
        "results_pq": res_pq,
        "features_pq": feat_pq,
        "manifest_path": mf_path,
        "pricing_path": pricing_path,
        "judge_preds": judge_preds,
        "judge_cache_path": None,
        "replay_tasks": build_mock_simulation_tasks(),
    }
