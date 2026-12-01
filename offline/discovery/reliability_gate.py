"""P1 Label Reliability Gate: dual strong-teacher agreement and Clef reproducibility."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from control_plane.config_loader.loader import ExecutionAction, LoadedConfig, load_config
from control_plane.jev_client.client import (
    JevDecisionClient,
    MalformedDecisionError,
    QuestionSpec,
)
from control_plane.privacy.redactor import redact_secrets
from offline.discovery.validator import validate_candidate_questions
from offline.ingest.pipeline import assert_no_split_leakage

_TEACHER_SYSTEM_PROMPT = (
    "You are an impartial, deterministic labeler classifying software and terminal tasks "
    "strictly from their pre-execution task description alone. Never assume unseen tool outputs, "
    "repository internals, or execution results. For each question, pick exactly one option from "
    "its allowed options list (choose 'unclear' only when the description genuinely leaves the "
    "answer indeterminate). Reply ONLY with a single JSON object of the form "
    '{"answers": {"<question_id>": "<chosen_option>", ...}}.'
)


class TeacherRefusalError(RuntimeError):
    """Raised when an upstream teacher refuses or content-filters a task prompt."""


class QuestionReliabilityMetrics(BaseModel):
    """Per-question inter-annotator agreement and Clef reproducibility metrics."""

    model_config = ConfigDict(frozen=True)

    n_tasks: int
    teacher_agreement: float
    n_agreed: int
    clef_match_on_agreed: float
    passed: bool
    rejection_reason: str | None = None


class ReliabilityReport(BaseModel):
    """Summary report emitted by the P1 Label Reliability Gate."""

    model_config = ConfigDict(frozen=True)

    passed_question_ids: list[str]
    rejected_reasons: dict[str, str]
    per_question_metrics: dict[str, QuestionReliabilityMetrics]
    min_teacher_agree: float = 0.85
    min_clef_match: float = 0.80
    total_questions: int = 0
    passed_count: int = 0
    rejected_count: int = 0
    skipped_tasks: list[dict[str, str]] = Field(default_factory=list)


def evaluate_label_reliability(
    teacher_a: dict[str, dict[str, str]],
    teacher_b: dict[str, dict[str, str]],
    clef_preds: dict[str, dict[str, str]],
    min_teacher_agree: float = 0.85,
    min_clef_match: float = 0.80,
    *,
    skipped_tasks: list[dict[str, str]] | None = None,
) -> ReliabilityReport:
    """Gate candidate questions by dual-teacher agreement and Clef match on agreed labels."""
    if not (0.0 <= min_teacher_agree <= 1.0):
        raise ValueError(f"min_teacher_agree must be in [0, 1], got {min_teacher_agree}")
    if not (0.0 <= min_clef_match <= 1.0):
        raise ValueError(f"min_clef_match must be in [0, 1], got {min_clef_match}")

    ordered_qids: list[str] = []
    seen_qids: set[str] = set()
    for mapping in (teacher_a, teacher_b, clef_preds):
        for per_task in mapping.values():
            for qid in per_task:
                if qid not in seen_qids:
                    seen_qids.add(qid)
                    ordered_qids.append(qid)

    ordered_tasks = list(teacher_a.keys())
    per_question: dict[str, QuestionReliabilityMetrics] = {}
    passed_ids: list[str] = []
    rejected_reasons: dict[str, str] = {}

    for qid in ordered_qids:
        overlap_tasks = [
            tid for tid in ordered_tasks if qid in teacher_a[tid] and qid in teacher_b.get(tid, {})
        ]
        n_tasks = len(overlap_tasks)
        if n_tasks == 0:
            reason = "no_overlapping_teacher_tasks"
            per_question[qid] = QuestionReliabilityMetrics(
                n_tasks=0,
                teacher_agreement=0.0,
                n_agreed=0,
                clef_match_on_agreed=0.0,
                passed=False,
                rejection_reason=reason,
            )
            rejected_reasons[qid] = reason
            continue

        agreed_pairs: list[tuple[str, str]] = []
        for tid in overlap_tasks:
            lbl_a = str(teacher_a[tid][qid]).strip()
            lbl_b = str(teacher_b[tid][qid]).strip()
            if lbl_a == lbl_b:
                agreed_pairs.append((tid, lbl_a))

        n_agreed = len(agreed_pairs)
        teacher_agreement = n_agreed / n_tasks

        clef_eval_count = sum(1 for tid, _ in agreed_pairs if qid in clef_preds.get(tid, {}))
        if n_agreed == 0 or clef_eval_count == 0:
            clef_match = 0.0
        else:
            clef_matches = sum(
                1
                for tid, lbl in agreed_pairs
                if str(clef_preds.get(tid, {}).get(qid, "")).strip() == lbl
            )
            clef_match = clef_matches / n_agreed

        reasons: list[str] = []
        if teacher_agreement + 1e-12 < min_teacher_agree:
            reasons.append(f"teacher_agreement={teacher_agreement:.3f} < {min_teacher_agree:.3f}")
        if n_agreed == 0:
            reasons.append("no_teacher_agreed_tasks")
        elif clef_eval_count == 0:
            reasons.append("no_clef_predictions_on_agreed_tasks")
        elif clef_match + 1e-12 < min_clef_match:
            reasons.append(f"clef_match_on_agreed={clef_match:.3f} < {min_clef_match:.3f}")

        passed = len(reasons) == 0
        rejection_reason = "; ".join(reasons) if reasons else None
        per_question[qid] = QuestionReliabilityMetrics(
            n_tasks=n_tasks,
            teacher_agreement=round(teacher_agreement, 6),
            n_agreed=n_agreed,
            clef_match_on_agreed=round(clef_match, 6),
            passed=passed,
            rejection_reason=rejection_reason,
        )
        if passed:
            passed_ids.append(qid)
        else:
            rejected_reasons[qid] = rejection_reason or "rejected"

    return ReliabilityReport(
        passed_question_ids=passed_ids,
        rejected_reasons=rejected_reasons,
        per_question_metrics=per_question,
        min_teacher_agree=min_teacher_agree,
        min_clef_match=min_clef_match,
        total_questions=len(ordered_qids),
        passed_count=len(passed_ids),
        rejected_count=len(rejected_reasons),
        skipped_tasks=list(skipped_tasks or []),
    )


def sample_discovery_tasks(
    parquet_path: Path,
    manifest_path: Path,
    sample_size: int = 20,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Stratified-sample discovery tasks across sources with strict split-leakage assertion."""
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")

    df = pd.read_parquet(parquet_path)
    required_cols = {"task_id", "split", "source_benchmark", "task_text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Parquet missing required columns: {sorted(missing)}")

    disc = (
        df[df["split"] == "discovery"][["task_id", "source_benchmark", "task_text"]]
        .drop_duplicates(subset=["task_id"])
        .sort_values("task_id")
    )
    all_disc_ids = [str(tid) for tid in disc["task_id"].tolist()]
    assert_no_split_leakage(all_disc_ids, manifest_path, allowed_splits={"discovery"})

    if disc.empty:
        raise ValueError("No discovery tasks available to sample")

    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in disc.to_dict(orient="records"):
        src = str(row["source_benchmark"])
        by_source[src].append(
            {
                "task_id": str(row["task_id"]),
                "source_benchmark": src,
                "task_text": str(row["task_text"]),
            }
        )

    rng = random.Random(seed)
    for src in sorted(by_source):
        rng.shuffle(by_source[src])

    total_available = len(all_disc_ids)
    target = min(sample_size, total_available)
    sources = sorted(by_source)

    # Largest-remainder stratified allocation ensuring >=1 per source when target >= len(sources).
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for src in sources:
        exact = (len(by_source[src]) / total_available) * target
        base = int(exact)
        if target >= len(sources) and base == 0:
            base = 1
        base = min(base, len(by_source[src]))
        quotas[src] = base
        remainders.append((exact - int(exact), src))

    allocated = sum(quotas.values())
    if allocated > target:
        for _, src in sorted(remainders, key=lambda item: (item[0], item[1])):
            while allocated > target and quotas[src] > 1:
                quotas[src] -= 1
                allocated -= 1
    elif allocated < target:
        for _, src in sorted(remainders, key=lambda item: (-item[0], item[1])):
            if allocated >= target:
                break
            if quotas[src] < len(by_source[src]):
                quotas[src] += 1
                allocated += 1

    sampled: list[dict[str, str]] = []
    for src in sources:
        sampled.extend(by_source[src][: quotas[src]])
    sampled.sort(key=lambda item: (item["source_benchmark"], item["task_id"]))

    assert_no_split_leakage(
        [row["task_id"] for row in sampled],
        manifest_path,
        allowed_splits={"discovery"},
    )
    return sampled


def _resolve_anthropic_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/v1/messages") or base.endswith("/messages"):
        return base
    if base.endswith("/v1"):
        return f"{base}/messages"
    return f"{base}/v1/messages"


def _resolve_openai_chat_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _find_execution_action(
    loaded_cfg: LoadedConfig,
    model_id: str,
    prefer_thinking: str | None = "none",
) -> ExecutionAction:
    matches = [a for a in loaded_cfg.execution_actions if a.model_id == model_id]
    if not matches:
        raise ValueError(f"Execution model {model_id!r} not found in config")
    for action in matches:
        if action.thinking == prefer_thinking:
            return action
    return matches[0]


def _extract_answers_json(raw_text: str, question_ids: set[str]) -> dict[str, str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("Teacher response did not contain valid JSON")
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Teacher JSON response must be an object")

    answers = parsed.get("answers")
    if isinstance(answers, dict):
        return {str(k): str(v) for k, v in answers.items()}
    if question_ids.issubset(parsed.keys()):
        return {str(k): str(parsed[k]) for k in question_ids}
    raise ValueError("Teacher JSON response missing 'answers' mapping")


def _normalize_choice(raw_choice: str, options: list[str]) -> str:
    cleaned = raw_choice.strip()
    if cleaned in options:
        return cleaned
    lowered = cleaned.lower()
    matches = [opt for opt in options if opt.lower() == lowered]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Invalid option {raw_choice!r}, expected one of {options}")


def _build_teacher_user_prompt(task_text: str, questions: list[QuestionSpec]) -> str:
    redacted_text, _ = redact_secrets(task_text)
    payload = {
        "task_description": redacted_text,
        "questions": [
            {"id": q.id, "prompt": q.prompt, "options": q.options}
            for q in questions
        ],
    }
    return (
        "Classify the following task description strictly from the pre-execution text below. "
        "Return JSON with key 'answers' mapping every question id to one of its options.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )


_DEFAULT_TEACHER_MAX_TOKENS = 8192
_URL_RE = re.compile(r"https?://\S+")


def _safe_exc_summary(exc: Exception | None) -> str:
    """Return a secret-free, single-line exception diagnostic summary."""
    if exc is None:
        return "UnknownError"
    redacted, _ = redact_secrets(str(exc))
    cleaned = " ".join(_URL_RE.sub("[URL]", redacted).split())
    if len(cleaned) > 180:
        cleaned = cleaned[:180].rstrip() + "..."
    return f"{type(exc).__name__}: {cleaned}" if cleaned else type(exc).__name__


async def _classify_teacher_chunk(
    client: httpx.AsyncClient,
    action: ExecutionAction,
    task_text: str,
    chunk: list[QuestionSpec],
    *,
    max_attempts: int = 3,
) -> dict[str, str]:
    """Call an Anthropic or OpenAI strong teacher on one chunk and validate option labels."""
    user_prompt = _build_teacher_user_prompt(task_text, chunk)
    q_by_id = {q.id: q for q in chunk}
    q_ids = set(q_by_id.keys())

    if action.llm_type == "anthropic_message":
        url = _resolve_anthropic_url(action.base_url)
        use_bearer = False
        body: dict[str, Any] = {
            "model": action.model_id,
            "max_tokens": _DEFAULT_TEACHER_MAX_TOKENS,
            "temperature": 0.0,
            "system": _TEACHER_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        }
    elif action.llm_type == "openai_completion":
        url = _resolve_openai_chat_url(action.base_url)
        use_bearer = True
        body = {
            "model": action.model_id,
            "temperature": 0.0,
            "max_tokens": _DEFAULT_TEACHER_MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _TEACHER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
    else:
        raise ValueError(f"Unsupported teacher llm_type: {action.llm_type!r}")

    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        headers: dict[str, str] = {"content-type": "application/json"}
        if action.llm_type == "anthropic_message":
            headers["anthropic-version"] = "2023-06-01"
            if use_bearer:
                headers["Authorization"] = f"Bearer {action.auth_token}"
            else:
                headers["x-api-key"] = action.auth_token
        else:
            headers["Authorization"] = f"Bearer {action.auth_token}"

        try:
            resp = await client.post(url, json=body, headers=headers)
            if action.llm_type == "anthropic_message" and resp.status_code in (401, 403) and not use_bearer:
                use_bearer = True
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                last_exc = RuntimeError(f"Teacher HTTP {resp.status_code}")
                await asyncio.sleep(min(2.0, 0.5 * (attempt + 1)))
                continue
            if not (200 <= resp.status_code < 300):
                raise RuntimeError(
                    f"Teacher {action.model_id} returned HTTP {resp.status_code}"
                )

            data = resp.json()
            if action.llm_type == "anthropic_message":
                if isinstance(data, dict) and data.get("stop_reason") == "refusal":
                    raise TeacherRefusalError(
                        f"Teacher {action.model_id} refused task (stop_reason=refusal)"
                    )
                blocks = data.get("content") or []
                raw_text = "".join(
                    str(b.get("text", ""))
                    for b in blocks
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            else:
                choices = data.get("choices") or []
                if (
                    choices
                    and isinstance(choices[0], dict)
                    and choices[0].get("finish_reason") == "content_filter"
                ):
                    raise TeacherRefusalError(
                        f"Teacher {action.model_id} refused task (finish_reason=content_filter)"
                    )
                raw_text = str(choices[0]["message"]["content"]) if choices else ""

            try:
                raw_answers = _extract_answers_json(raw_text, q_ids)
                return {
                    qid: _normalize_choice(raw_answers[qid], q_by_id[qid].options)
                    for qid in q_by_id
                }
            except (ValueError, KeyError, TypeError) as parse_exc:
                stop_reason = data.get("stop_reason") if isinstance(data, dict) else None
                if stop_reason == "max_tokens":
                    raise ValueError(
                        f"Teacher response truncated at stop_reason=max_tokens ({type(parse_exc).__name__})"
                    ) from parse_exc
                raise
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                await asyncio.sleep(min(2.0, 0.5 * (attempt + 1)))
                continue

    raise RuntimeError(
        f"Teacher {action.model_id} classification failed after {max_attempts} attempts "
        f"({_safe_exc_summary(last_exc)})"
    )


async def _classify_task_with_teacher(
    client: httpx.AsyncClient,
    action: ExecutionAction,
    task_text: str,
    questions: list[QuestionSpec],
    *,
    teacher_chunk_size: int = 15,
    max_attempts: int = 3,
) -> dict[str, str]:
    """Classify all questions with a strong teacher in bounded chunks."""
    if teacher_chunk_size < 1:
        raise ValueError(f"teacher_chunk_size must be positive, got {teacher_chunk_size}")

    labels: dict[str, str] = {}
    for start in range(0, len(questions), teacher_chunk_size):
        chunk = questions[start : start + teacher_chunk_size]
        chunk_labels = await _classify_teacher_chunk(
            client,
            action,
            task_text,
            chunk,
            max_attempts=max_attempts,
        )
        labels.update(chunk_labels)
    return labels


async def _classify_task_with_clef(
    jev_client: JevDecisionClient,
    task_text: str,
    questions: list[QuestionSpec],
    *,
    clef_chunk_size: int = 9,
    max_attempts: int = 3,
) -> dict[str, str]:
    """Run JevDecisionClient in chunks and map each question to its argmax option."""
    if not (1 <= clef_chunk_size <= 60):
        raise ValueError(f"clef_chunk_size must be in [1, 60], got {clef_chunk_size}")

    labels: dict[str, str] = {}
    for start in range(0, len(questions), clef_chunk_size):
        chunk = questions[start : start + clef_chunk_size]
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                res = await jev_client.classify_once(
                    task_text,
                    chunk,
                    allow_candidate_batch=True,
                )
                for q in chunk:
                    probs = res.probabilities[q.id]
                    labels[q.id] = max(q.options, key=lambda opt: probs[opt])
                break
            except (MalformedDecisionError, httpx.HTTPError) as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    await asyncio.sleep(min(2.0, 0.5 * (attempt + 1)))
                    continue
                raise
        else:  # pragma: no cover - defensive
            if last_exc is not None:
                raise last_exc
    return labels


async def run_live_reliability_gate(
    *,
    candidates: list[QuestionSpec],
    sampled_tasks: list[dict[str, str]],
    loaded_config: LoadedConfig,
    teacher_a_model: str = "claude-opus-5-5",
    teacher_b_model: str = "gpt-6.2-sol",
    min_teacher_agree: float = 0.85,
    min_clef_match: float = 0.80,
    timeout_sec: float = 30.0,
    teacher_chunk_size: int = 15,
    clef_chunk_size: int = 9,
    max_concurrency: int = 4,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[ReliabilityReport, list[QuestionSpec]]:
    """Run live dual strong teachers and Clef on sampled discovery tasks and filter candidates."""
    teacher_a_action = _find_execution_action(loaded_config, teacher_a_model)
    teacher_b_action = _find_execution_action(loaded_config, teacher_b_model)

    client_kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout_sec),
        "follow_redirects": False,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    teacher_a_preds: dict[str, dict[str, str]] = {}
    teacher_b_preds: dict[str, dict[str, str]] = {}
    clef_preds: dict[str, dict[str, str]] = {}
    skipped_tasks: list[dict[str, str]] = []

    async with (
        httpx.AsyncClient(**client_kwargs) as http_client,
        JevDecisionClient(
            loaded_config.decision_model,
            redact_enabled=True,
            timeout_sec=timeout_sec,
            transport=transport,
        ) as jev_client,
    ):

        async def _eval_one(task: dict[str, str]) -> None:
            tid = task["task_id"]
            text = task["task_text"]
            async with semaphore:
                results = await asyncio.gather(
                    _classify_task_with_teacher(
                        http_client,
                        teacher_a_action,
                        text,
                        candidates,
                        teacher_chunk_size=teacher_chunk_size,
                    ),
                    _classify_task_with_teacher(
                        http_client,
                        teacher_b_action,
                        text,
                        candidates,
                        teacher_chunk_size=teacher_chunk_size,
                    ),
                    _classify_task_with_clef(
                        jev_client, text, candidates, clef_chunk_size=clef_chunk_size
                    ),
                    return_exceptions=True,
                )

            for res in results:
                if isinstance(res, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
                    raise res
            refusal = next((r for r in results if isinstance(r, TeacherRefusalError)), None)
            if refusal is not None:
                skipped_tasks.append({"task_id": tid, "reason": _safe_exc_summary(refusal)})
                return
            for res in results:
                if isinstance(res, BaseException):
                    raise res

            ta_res, tb_res, cl_res = results
            assert isinstance(ta_res, dict) and isinstance(tb_res, dict) and isinstance(cl_res, dict)
            teacher_a_preds[tid] = ta_res
            teacher_b_preds[tid] = tb_res
            clef_preds[tid] = cl_res

        await asyncio.gather(*(_eval_one(t) for t in sampled_tasks))

    if not teacher_a_preds:
        raise RuntimeError(
            f"All {len(sampled_tasks)} sampled tasks were refused by upstream teachers; zero valid tasks remain"
        )
    skipped_tasks.sort(key=lambda item: item["task_id"])

    report = evaluate_label_reliability(
        teacher_a=teacher_a_preds,
        teacher_b=teacher_b_preds,
        clef_preds=clef_preds,
        min_teacher_agree=min_teacher_agree,
        min_clef_match=min_clef_match,
        skipped_tasks=skipped_tasks,
    )
    passed_set = set(report.passed_question_ids)
    passed_questions = [q for q in candidates if q.id in passed_set]
    return report, passed_questions


def _load_precomputed_predictions(path: Path) -> dict[str, dict[str, str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Predictions file {path} must be a JSON object")
    parsed: dict[str, dict[str, str]] = {}
    for tid, qmap in raw.items():
        if not isinstance(qmap, Mapping):
            raise ValueError(f"Task entry {tid!r} in {path} must be a JSON object")
        parsed[str(tid)] = {str(qid): str(lbl) for qid, lbl in qmap.items()}
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/candidate_questions.json"),
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/processed/benchmark_results.parquet"),
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("docs/config.yaml"))
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--min-teacher-agree", type=float, default=0.85)
    parser.add_argument("--min-clef-match", type=float, default=0.80)
    parser.add_argument("--timeout-sec", type=float, default=30.0)
    parser.add_argument("--teacher-chunk-size", type=int, default=15)
    parser.add_argument("--clef-chunk-size", type=int, default=9)
    parser.add_argument("--teacher-a-model", type=str, default="claude-opus-5-5")
    parser.add_argument("--teacher-b-model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--teacher-a", type=Path, default=None)
    parser.add_argument("--teacher-b", type=Path, default=None)
    parser.add_argument("--clef", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    candidates = validate_candidate_questions(args.candidates)
    precomputed = (args.teacher_a, args.teacher_b, args.clef)
    all_precomputed = all(p is not None for p in precomputed)
    any_precomputed = any(p is not None for p in precomputed)
    if any_precomputed and not all_precomputed:
        raise ValueError(
            "Either provide all three of --teacher-a, --teacher-b, --clef, or omit all three for live mode"
        )

    sampled_task_ids: list[str] = []
    per_source_sample_counts: dict[str, int] = {}

    if all_precomputed:
        assert args.teacher_a is not None and args.teacher_b is not None and args.clef is not None
        ta = _load_precomputed_predictions(args.teacher_a)
        tb = _load_precomputed_predictions(args.teacher_b)
        cl = _load_precomputed_predictions(args.clef)
        if args.manifest is not None:
            union_tids = sorted(set(ta) | set(tb) | set(cl))
            assert_no_split_leakage(union_tids, args.manifest, allowed_splits={"discovery"})
        report = evaluate_label_reliability(
            teacher_a=ta,
            teacher_b=tb,
            clef_preds=cl,
            min_teacher_agree=args.min_teacher_agree,
            min_clef_match=args.min_clef_match,
        )
        passed_set = set(report.passed_question_ids)
        passed_questions = [q for q in candidates if q.id in passed_set]
        sampled_task_ids = sorted(ta.keys())
        mode = "precomputed"
    else:
        manifest_path = args.manifest or Path("data/dataset_split_manifest.json")
        sampled_tasks = sample_discovery_tasks(
            parquet_path=args.parquet,
            manifest_path=manifest_path,
            sample_size=args.sample_size,
            seed=args.seed,
        )
        sampled_task_ids = [t["task_id"] for t in sampled_tasks]
        per_source_sample_counts = dict(
            sorted(Counter(t["source_benchmark"] for t in sampled_tasks).items())
        )
        loaded_cfg = load_config(args.config)
        report, passed_questions = asyncio.run(
            run_live_reliability_gate(
                candidates=candidates,
                sampled_tasks=sampled_tasks,
                loaded_config=loaded_cfg,
                teacher_a_model=args.teacher_a_model,
                teacher_b_model=args.teacher_b_model,
                min_teacher_agree=args.min_teacher_agree,
                min_clef_match=args.min_clef_match,
                timeout_sec=args.timeout_sec,
                teacher_chunk_size=args.teacher_chunk_size,
                clef_chunk_size=args.clef_chunk_size,
            )
        )
        mode = "live"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            [q.model_dump() for q in passed_questions],
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report_path = args.report_out or args.out.parent / f"{args.out.stem}_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_doc = {
        "schema_version": "1.0",
        "mode": mode,
        "teacher_a_model": args.teacher_a_model,
        "teacher_b_model": args.teacher_b_model,
        "sample_size": len(sampled_task_ids),
        "per_source_sample_counts": per_source_sample_counts,
        "sampled_task_ids": sampled_task_ids,
        **report.model_dump(),
    }
    report_path.write_text(
        json.dumps(report_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Reliability gate ({mode}): {report.passed_count}/{report.total_questions} passed "
        f"({len(report.skipped_tasks)} skipped) -> {args.out} (report: {report_path})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
