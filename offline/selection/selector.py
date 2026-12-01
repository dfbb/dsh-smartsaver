"""P2 Clef batch classification, collinearity pruning, ablation, and 5-fold grouped nested CV."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from control_plane.config_loader.loader import load_config
from control_plane.jev_client.client import (
    JevDecisionClient,
    MalformedDecisionError,
    QuestionSpec,
)
from control_plane.privacy.redactor import redact_secrets
from offline.ingest.pipeline import assert_no_split_leakage

_HASH_META_KEY = b"dsh_question_hashes"
_PROB_SUM_MIN = 0.95
_PROB_SUM_MAX = 1.05
_URL_RE = re.compile(r"https?://\S+")


class BatchClassifyReport(BaseModel):
    """Execution telemetry summary from incremental Clef batch classification."""

    model_config = ConfigDict(frozen=True)

    out_features: Path
    total_tasks: int
    total_questions: int
    tasks_evaluated: int
    logical_requests: int
    http_attempts: int
    retries: int
    failed_requests: int
    failure_rate: float
    avg_latency_ms: float
    total_cost_usd: float
    skipped_existing_cells: int


class CollinearDropRecord(BaseModel):
    """Audit record for a candidate question pruned due to high Pearson collinearity."""

    model_config = ConfigDict(frozen=True)

    kept_question_id: str
    abs_pearson_r: float
    pearson_r: float
    dropped_single_cv_auc: float
    kept_single_cv_auc: float


class AblationRow(BaseModel):
    """Single row of the forward-selection, leave-one-out, or baseline ablation report."""

    model_config = ConfigDict(frozen=True)

    stage: Literal["forward_step", "leave_one_out", "baseline"]
    step: int
    question_id: str | None = None
    removed_question_id: str | None = None
    num_questions: int
    question_ids: list[str]
    cv_auc: float
    cv_brier: float
    cv_logloss: float
    delta_auc: float | None = None
    delta_brier: float | None = None
    delta_logloss: float | None = None
    mean_fold_auc: float | None = None
    std_fold_auc: float | None = None


class SelectionOutput(BaseModel):
    """Frozen <=9-question selection output with deterministic SHA-256 and CV/ablation data."""

    model_config = ConfigDict(frozen=True)

    selected_questions: list[QuestionSpec]
    questions_sha256: str
    ablation_rows: list[AblationRow]
    collinear_dropped: dict[str, CollinearDropRecord]
    cv_summary: dict[str, Any]
    single_question_scores: dict[str, dict[str, float]]


def feature_col_name(question_id: str, option: str) -> str:
    """Return canonical Clef probability column name for ``clef_features.parquet``."""
    return f"q__{question_id}__{option}"


def compute_questions_sha256(questions: Sequence[QuestionSpec]) -> str:
    """Compute deterministic SHA-256 over the ordered canonical question specs."""
    payload = [q.model_dump() for q in questions]
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _question_spec_signature(question: QuestionSpec) -> str:
    canonical = json.dumps(
        question.model_dump(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_candidate_questions_list(path: Path) -> list[QuestionSpec]:
    """Load and validate candidate QuestionSpec items from a list or {'questions': [...]} JSON."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Candidate questions file not found: {file_path}")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("questions")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Candidate questions JSON must be a list or {'questions': [...]} object")

    if not isinstance(items, list) or not items:
        raise ValueError("Candidate questions list must be non-empty")

    specs = [QuestionSpec.model_validate(item) for item in items]
    seen_ids: set[str] = set()
    for spec in specs:
        if spec.id in seen_ids:
            raise ValueError(f"Duplicate candidate question id: {spec.id!r}")
        seen_ids.add(spec.id)
    return specs


def load_frozen_questions(path: Path) -> tuple[list[QuestionSpec], str]:
    """Load frozen ``questions.json``, verify SHA-256 checksum, and return (questions, sha256)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Frozen questions file not found: {file_path}")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Frozen questions file {file_path} must be a JSON object")

    raw_qs = raw.get("questions")
    if not isinstance(raw_qs, list) or not (1 <= len(raw_qs) <= 9):
        raise ValueError("Frozen questions JSON must contain 1..9 items under 'questions'")

    questions = [QuestionSpec.model_validate(item) for item in raw_qs]
    seen_ids: set[str] = set()
    for q in questions:
        if q.id in seen_ids:
            raise ValueError(f"Duplicate frozen question id: {q.id!r}")
        seen_ids.add(q.id)

    expected_sha = raw.get("questions_sha256")
    if not isinstance(expected_sha, str) or not expected_sha.strip():
        raise ValueError("Frozen questions JSON missing non-empty 'questions_sha256'")
    actual_sha = compute_questions_sha256(questions)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Frozen questions checksum mismatch: expected {expected_sha}, got {actual_sha}"
        )
    return questions, expected_sha


def write_frozen_questions(selection: SelectionOutput, out_path: Path) -> Path:
    """Atomically write frozen ``questions.json`` with canonical ordering and SHA-256."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": "1.0",
        "questions": [q.model_dump() for q in selection.selected_questions],
        "questions_sha256": selection.questions_sha256,
        "ablation_rows": [row.model_dump() for row in selection.ablation_rows],
        "collinear_dropped": {
            k: v.model_dump() for k, v in selection.collinear_dropped.items()
        },
        "cv_summary": selection.cv_summary,
        "single_question_scores": selection.single_question_scores,
    }
    payload = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest


def _safe_exc_summary(exc: Exception | None) -> str:
    if exc is None:
        return "UnknownError"
    redacted, _ = redact_secrets(str(exc))
    cleaned = " ".join(_URL_RE.sub("[URL]", redacted).split())
    if len(cleaned) > 160:
        cleaned = cleaned[:160].rstrip() + "..."
    return f"{type(exc).__name__}: {cleaned}" if cleaned else type(exc).__name__


def _read_existing_features_and_hashes(
    path: Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.read_parquet(path)
    if "task_id" not in df.columns:
        raise ValueError(f"Existing features parquet {path} missing required 'task_id' column")
    hashes: dict[str, str] = {}
    schema = pq.read_schema(path)
    if schema.metadata and _HASH_META_KEY in schema.metadata:
        raw_meta = json.loads(schema.metadata[_HASH_META_KEY].decode("utf-8"))
        if isinstance(raw_meta, dict):
            hashes = {str(k): str(v) for k, v in raw_meta.items()}
    return df, hashes


def _write_features_parquet(
    df: pd.DataFrame,
    question_hashes: Mapping[str, str],
    out_path: Path,
) -> None:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ordered_df = df.sort_values("task_id").reset_index(drop=True)
    ordered_df["task_id"] = ordered_df["task_id"].astype(str)
    for col in ordered_df.columns:
        if col != "task_id":
            ordered_df[col] = pd.to_numeric(ordered_df[col], errors="coerce").astype("float64")

    table = pa.Table.from_pandas(ordered_df, preserve_index=False)
    merged_meta = dict(table.schema.metadata or {})
    merged_meta[_HASH_META_KEY] = json.dumps(
        dict(sorted(question_hashes.items())),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    table = table.replace_schema_metadata(merged_meta)

    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _cell_probs_are_valid(values: Sequence[float | None]) -> bool:
    total = 0.0
    for val in values:
        if val is None or not np.isfinite(val):
            return False
        if val < 0.0 or val > 1.0:
            return False
        total += float(val)
    return _PROB_SUM_MIN <= total <= _PROB_SUM_MAX


async def batch_classify_tasks_with_report(
    parquet_path: Path,
    questions: list[QuestionSpec],
    client: JevDecisionClient,
    out_features: Path,
    merge_existing: bool = True,
    *,
    clef_chunk_size: int = 9,
    concurrency: int = 8,
    max_attempts: int = 3,
    max_failure_rate: float = 0.005,
    checkpoint_every: int = 25,
    retry_base_delay_sec: float = 0.25,
) -> BatchClassifyReport:
    """Incrementally classify benchmark tasks with Clef and merge into ``clef_features.parquet``."""
    if not questions:
        raise ValueError("questions must be non-empty")
    seen_qids: set[str] = set()
    validated_questions: list[QuestionSpec] = []
    for raw_q in questions:
        q = QuestionSpec.model_validate(raw_q)
        if q.id in seen_qids:
            raise ValueError(f"Duplicate question id: {q.id!r}")
        seen_qids.add(q.id)
        validated_questions.append(q)

    if not (1 <= clef_chunk_size <= 60):
        raise ValueError(f"clef_chunk_size must be in [1, 60], got {clef_chunk_size}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    if not (0.0 < max_failure_rate <= 1.0):
        raise ValueError(f"max_failure_rate must be in (0, 1], got {max_failure_rate}")

    src_df = pd.read_parquet(parquet_path)
    missing_src_cols = {"task_id", "task_text"} - set(src_df.columns)
    if missing_src_cols:
        raise ValueError(f"Results parquet missing columns: {sorted(missing_src_cols)}")

    tasks_df = (
        src_df[["task_id", "task_text"]]
        .drop_duplicates(subset=["task_id"])
        .sort_values("task_id")
    )
    if tasks_df.empty:
        raise ValueError("No tasks found in parquet_path")

    task_texts: dict[str, str] = {}
    for row in tasks_df.to_dict(orient="records"):
        tid = str(row["task_id"]).strip()
        txt = "" if pd.isna(row["task_text"]) else str(row["task_text"]).strip()
        if not tid or not txt:
            raise ValueError(f"Task {tid!r} has empty task_text")
        task_texts[tid] = txt

    current_hashes = {q.id: _question_spec_signature(q) for q in validated_questions}
    out_path = Path(out_features)

    # Build in-memory feature store keyed by task_id -> {col_name: float}.
    feature_store: dict[str, dict[str, float]] = {tid: {} for tid in task_texts}
    preserved_cols: list[str] = []
    merged_hashes: dict[str, str] = {}
    rewritten_qids: set[str] = set()

    if merge_existing and out_path.is_file():
        existing_df, prev_hashes = _read_existing_features_and_hashes(out_path)
        merged_hashes.update(prev_hashes)
        for qid, cur_sig in current_hashes.items():
            prev_sig = prev_hashes.get(qid)
            if prev_sig is not None and prev_sig != cur_sig:
                rewritten_qids.add(qid)

        rewritten_prefixes = tuple(f"q__{qid}__" for qid in rewritten_qids)
        existing_non_id_cols = [c for c in existing_df.columns if c != "task_id"]
        for col in existing_non_id_cols:
            if rewritten_prefixes and col.startswith(rewritten_prefixes):
                continue
            preserved_cols.append(col)

        for row in existing_df.to_dict(orient="records"):
            tid = str(row["task_id"]).strip()
            if tid not in feature_store:
                feature_store[tid] = {}
            bucket = feature_store[tid]
            for col in preserved_cols:
                val = row.get(col)
                if val is not None and not pd.isna(val):
                    bucket[col] = float(val)

    all_task_ids = sorted(feature_store.keys())
    requested_cols = [
        feature_col_name(q.id, opt) for q in validated_questions for opt in q.options
    ]
    all_cols = list(dict.fromkeys([*preserved_cols, *requested_cols]))

    work_items: list[tuple[str, list[QuestionSpec]]] = []
    skipped_existing_cells = 0
    tasks_needing_eval: set[str] = set()

    for tid in sorted(task_texts.keys()):
        bucket = feature_store[tid]
        missing_qs: list[QuestionSpec] = []
        for q in validated_questions:
            if q.id in rewritten_qids:
                missing_qs.append(q)
                continue
            q_cols = [feature_col_name(q.id, opt) for opt in q.options]
            vals = [bucket.get(col) for col in q_cols]
            if _cell_probs_are_valid(vals):
                skipped_existing_cells += 1
            else:
                missing_qs.append(q)
        if missing_qs:
            tasks_needing_eval.add(tid)
            for start in range(0, len(missing_qs), clef_chunk_size):
                work_items.append((tid, missing_qs[start : start + clef_chunk_size]))

    merged_hashes.update(current_hashes)

    def _build_dataframe() -> pd.DataFrame:
        rows_data: dict[str, list[Any]] = {"task_id": all_task_ids}
        for col in all_cols:
            rows_data[col] = [feature_store[tid].get(col, np.nan) for tid in all_task_ids]
        return pd.DataFrame(rows_data)

    logical_requests = len(work_items)
    http_attempts = 0
    retries = 0
    failed_requests = 0
    latencies_ms: list[float] = []
    total_cost_usd = 0.0
    completed_since_checkpoint = 0
    last_failure_summary = ""

    if work_items:
        semaphore = asyncio.Semaphore(concurrency)
        write_lock = asyncio.Lock()

        async def _run_chunk(tid: str, chunk: list[QuestionSpec]) -> None:
            nonlocal http_attempts, retries, failed_requests
            nonlocal total_cost_usd, completed_since_checkpoint, last_failure_summary

            text = task_texts[tid]
            chunk_attempts = 0
            last_exc: Exception | None = None
            res = None

            async with semaphore:
                for attempt in range(max_attempts):
                    chunk_attempts += 1
                    try:
                        res = await client.classify_once(
                            text, chunk, allow_candidate_batch=True
                        )
                        break
                    except (MalformedDecisionError, httpx.HTTPError) as exc:
                        last_exc = exc
                        if attempt + 1 < max_attempts:
                            delay = min(2.0, retry_base_delay_sec * (2**attempt))
                            if delay > 0:
                                await asyncio.sleep(delay)
                            continue

            async with write_lock:
                http_attempts += chunk_attempts
                retries += max(0, chunk_attempts - 1)
                if res is None:
                    failed_requests += 1
                    last_failure_summary = _safe_exc_summary(last_exc)
                else:
                    latencies_ms.append(float(res.latency_ms))
                    total_cost_usd += float(res.classifier_cost_usd)
                    bucket = feature_store[tid]
                    for q in chunk:
                        probs = res.probabilities[q.id]
                        for opt in q.options:
                            bucket[feature_col_name(q.id, opt)] = float(probs[opt])
                completed_since_checkpoint += 1
                if checkpoint_every > 0 and completed_since_checkpoint >= checkpoint_every:
                    _write_features_parquet(_build_dataframe(), merged_hashes, out_path)
                    completed_since_checkpoint = 0

        async def _execute_all() -> None:
            await asyncio.gather(*(_run_chunk(tid, chunk) for tid, chunk in work_items))

        if client._client is None:
            async with client:
                await _execute_all()
        else:
            await _execute_all()

    if work_items or not out_path.is_file() or rewritten_qids or not merge_existing:
        _write_features_parquet(_build_dataframe(), merged_hashes, out_path)

    failure_rate = (failed_requests / logical_requests) if logical_requests > 0 else 0.0
    if failure_rate >= max_failure_rate:
        raise RuntimeError(
            f"Clef batch failure rate {failure_rate:.4%} >= {max_failure_rate:.4%} "
            f"({failed_requests}/{logical_requests} failed; last={last_failure_summary})"
        )

    avg_latency = float(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
    return BatchClassifyReport(
        out_features=out_path,
        total_tasks=len(task_texts),
        total_questions=len(validated_questions),
        tasks_evaluated=len(tasks_needing_eval),
        logical_requests=logical_requests,
        http_attempts=http_attempts,
        retries=retries,
        failed_requests=failed_requests,
        failure_rate=round(failure_rate, 6),
        avg_latency_ms=round(avg_latency, 3),
        total_cost_usd=round(total_cost_usd, 6),
        skipped_existing_cells=skipped_existing_cells,
    )


async def batch_classify_tasks(
    parquet_path: Path,
    questions: list[QuestionSpec],
    client: JevDecisionClient,
    out_features: Path,
    merge_existing: bool = True,
    *,
    clef_chunk_size: int = 9,
    concurrency: int = 8,
    max_attempts: int = 3,
    max_failure_rate: float = 0.005,
    checkpoint_every: int = 25,
    retry_base_delay_sec: float = 0.25,
) -> Path:
    """Incrementally classify tasks via JevDecisionClient and return ``out_features``."""
    report = await batch_classify_tasks_with_report(
        parquet_path=parquet_path,
        questions=questions,
        client=client,
        out_features=out_features,
        merge_existing=merge_existing,
        clef_chunk_size=clef_chunk_size,
        concurrency=concurrency,
        max_attempts=max_attempts,
        max_failure_rate=max_failure_rate,
        checkpoint_every=checkpoint_every,
        retry_base_delay_sec=retry_base_delay_sec,
    )
    return report.out_features


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return 0.0
    xf = x[mask]
    yf = y[mask]
    dx = xf - float(np.mean(xf))
    dy = yf - float(np.mean(yf))
    denom = float(np.sqrt(float(np.dot(dx, dx)) * float(np.dot(dy, dy))))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(float(np.dot(dx, dy)) / denom, -1.0, 1.0))


def _question_model_feature_cols(q: QuestionSpec) -> list[str]:
    """Return linearly independent probability feature columns for a QuestionSpec."""
    non_unclear = [opt for opt in q.options if opt != "unclear"]
    if len(non_unclear) <= 1:
        return [feature_col_name(q.id, non_unclear[0])]
    chosen = [*non_unclear[:-1], "unclear"]
    return [feature_col_name(q.id, opt) for opt in chosen]


def _question_collinearity_channels(q: QuestionSpec) -> list[str]:
    """Return discriminative non-unclear channels (falling back to unclear if needed)."""
    non_unclear = [opt for opt in q.options if opt != "unclear"]
    return [feature_col_name(q.id, opt) for opt in non_unclear]


def _pairwise_question_corr(
    q_a: QuestionSpec,
    q_b: QuestionSpec,
    feat_df: pd.DataFrame,
) -> float:
    """Compute signed Pearson r with maximum |r| across discriminative answer channels."""
    ch_a = _question_collinearity_channels(q_a)
    ch_b = _question_collinearity_channels(q_b)

    best_r = 0.0
    best_abs = -1.0
    compared_non_const = False

    # Compare matching option names when identical; otherwise compare primary channels.
    if q_a.options == q_b.options:
        pairs = list(zip(ch_a, ch_b))
    else:
        pairs = [(ch_a[0], ch_b[0])]

    for col_a, col_b in pairs:
        va = feat_df[col_a].to_numpy(dtype=np.float64)
        vb = feat_df[col_b].to_numpy(dtype=np.float64)
        if np.nanstd(va) > 1e-12 and np.nanstd(vb) > 1e-12:
            compared_non_const = True
            r = _safe_pearson_r(va, vb)
            if abs(r) > best_abs:
                best_abs = abs(r)
                best_r = r

    if not compared_non_const:
        ua = feat_df[feature_col_name(q_a.id, "unclear")].to_numpy(dtype=np.float64)
        ub = feat_df[feature_col_name(q_b.id, "unclear")].to_numpy(dtype=np.float64)
        return _safe_pearson_r(ua, ub)
    return best_r


def _make_cv_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    pos_groups = len(np.unique(groups[y == 1]))
    neg_groups = len(np.unique(groups[y == 0]))
    actual_splits = min(n_splits, len(unique_groups), pos_groups, neg_groups)
    if actual_splits < 2:
        raise ValueError(
            "Insufficient distinct groups per class for StratifiedGroupKFold "
            f"(pos_groups={pos_groups}, neg_groups={neg_groups})"
        )
    splitter = StratifiedGroupKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in splitter.split(np.zeros_like(y), y, groups)]


def _compute_metrics(
    y: np.ndarray,
    p_oof: np.ndarray,
    fold_aucs: Sequence[float],
) -> tuple[float, float, float, float, float]:
    clipped = np.clip(p_oof, 1e-6, 1.0 - 1e-6)
    oof_auc = float(roc_auc_score(y, clipped)) if len(np.unique(y)) >= 2 else 0.5
    oof_brier = float(brier_score_loss(y, clipped))
    oof_logloss = float(log_loss(y, clipped, labels=[0, 1]))
    mean_fold = float(np.mean(fold_aucs)) if fold_aucs else oof_auc
    std_fold = float(np.std(fold_aucs)) if fold_aucs else 0.0
    return oof_auc, oof_brier, oof_logloss, mean_fold, std_fold


def _eval_question_subset(
    qids: Sequence[str],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    X_by_qid: Mapping[str, np.ndarray],
    y: np.ndarray,
    seed: int,
    *,
    reg_c: float = 0.25,
) -> tuple[float, float, float, float, float]:
    X = np.hstack([X_by_qid[qid] for qid in qids])
    has_nans = bool(np.isnan(X).any())
    p_oof = np.zeros(len(y), dtype=np.float64)
    fold_aucs: list[float] = []

    for tr_idx, va_idx in splits:
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        if has_nans:
            imputer = SimpleImputer(strategy="median")
            X_tr = imputer.fit_transform(X_tr)
            X_va = imputer.transform(X_va)

        if len(np.unique(y_tr)) < 2:
            probs = np.full(len(va_idx), float(np.mean(y_tr)), dtype=np.float64)
        else:
            clf = LogisticRegression(
                C=reg_c, solver="lbfgs", max_iter=1000, random_state=seed
            )
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_va)[:, 1]
        p_oof[va_idx] = probs
        if len(np.unique(y_va)) >= 2:
            fold_aucs.append(float(roc_auc_score(y_va, probs)))

    return _compute_metrics(y, p_oof, fold_aucs)


def _eval_weighted_targets(
    qids: Sequence[str],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    X_by_qid: Mapping[str, np.ndarray],
    targets: Sequence[tuple[str, np.ndarray, float]],
    seed: int,
    *,
    reg_c: float = 0.25,
) -> tuple[float, tuple[float, float, float, float, float], dict[str, dict[str, float]]]:
    """Evaluate a question subset across weighted routing targets using grouped CV."""
    per_target: dict[str, dict[str, float]] = {}
    primary_metrics: tuple[float, float, float, float, float] | None = None
    total_obj = 0.0

    for idx, (t_name, y_vec, weight) in enumerate(targets):
        metrics = _eval_question_subset(
            qids, splits, X_by_qid, y_vec, seed, reg_c=reg_c
        )
        auc, brier, ll, mean_f, std_f = metrics
        if idx == 0:
            primary_metrics = metrics
        per_target[t_name] = {
            "weight": weight,
            "cv_auc": auc,
            "cv_brier": brier,
            "cv_logloss": ll,
            "mean_fold_auc": mean_f,
            "std_fold_auc": std_f,
        }
        total_obj += weight * (auc - 0.5 * brier)

    assert primary_metrics is not None
    return total_obj, primary_metrics, per_target


def _run_pruning_and_forward_on_subset(
    candidates: Sequence[QuestionSpec],
    orig_order: Mapping[str, int],
    feat_subset: pd.DataFrame,
    X_by_qid: Mapping[str, np.ndarray],
    targets: Sequence[tuple[str, np.ndarray, float]],
    groups: np.ndarray,
    *,
    max_questions: int,
    corr_threshold: float,
    n_splits: int,
    seed: int,
    reg_c: float = 0.25,
    min_obj_gain: float = 0.005,
) -> tuple[
    list[QuestionSpec],
    dict[str, CollinearDropRecord],
    dict[str, dict[str, float]],
    list[AblationRow],
    list[tuple[np.ndarray, np.ndarray]],
]:
    primary_y = targets[0][1]
    splits = _make_cv_splits(primary_y, groups, n_splits=n_splits, seed=seed)

    single_scores: dict[str, dict[str, float]] = {}
    single_objs: dict[str, float] = {}
    for q in candidates:
        obj, (auc, brier, ll, mean_f, std_f), per_t = _eval_weighted_targets(
            [q.id], splits, X_by_qid, targets, seed, reg_c=reg_c
        )
        single_objs[q.id] = obj
        entry: dict[str, float] = {
            "cv_auc": round(auc, 6),
            "cv_brier": round(brier, 6),
            "cv_logloss": round(ll, 6),
            "mean_fold_auc": round(mean_f, 6),
            "std_fold_auc": round(std_f, 6),
            "weighted_objective": round(obj, 6),
        }
        if "strong_pass" in per_t:
            entry["strong_pass_cv_auc"] = round(per_t["strong_pass"]["cv_auc"], 6)
        single_scores[q.id] = entry

    ranked = sorted(
        candidates,
        key=lambda q: (
            round(single_objs[q.id], 8),
            round(single_scores[q.id]["cv_auc"], 8),
            round(-single_scores[q.id]["cv_brier"], 8),
            -orig_order[q.id],
        ),
        reverse=True,
    )

    survivors: list[QuestionSpec] = []
    collinear_dropped: dict[str, CollinearDropRecord] = {}
    for q in ranked:
        best_kept: QuestionSpec | None = None
        best_r = 0.0
        best_abs = -1.0
        for kept in survivors:
            r_val = _pairwise_question_corr(q, kept, feat_subset)
            if abs(r_val) >= corr_threshold and abs(r_val) > best_abs:
                best_abs = abs(r_val)
                best_r = r_val
                best_kept = kept
        if best_kept is not None:
            collinear_dropped[q.id] = CollinearDropRecord(
                kept_question_id=best_kept.id,
                abs_pearson_r=round(best_abs, 6),
                pearson_r=round(best_r, 6),
                dropped_single_cv_auc=single_scores[q.id]["cv_auc"],
                kept_single_cv_auc=single_scores[best_kept.id]["cv_auc"],
            )
        else:
            survivors.append(q)

    selected: list[QuestionSpec] = []
    remaining = list(survivors)
    forward_rows: list[AblationRow] = []

    prior_p = np.zeros(len(primary_y), dtype=np.float64)
    for tr_idx, va_idx in splits:
        prior_p[va_idx] = float(np.mean(primary_y[tr_idx]))
    _, base_brier, base_ll, _, _ = _compute_metrics(primary_y, prior_p, [])
    cur_auc = 0.5
    cur_brier = base_brier
    cur_ll = base_ll
    cur_obj = 0.0
    for _t_name, y_vec, weight in targets:
        tp = np.zeros(len(y_vec), dtype=np.float64)
        for tr_idx, va_idx in splits:
            tp[va_idx] = float(np.mean(y_vec[tr_idx]))
        _, tb, _, _, _ = _compute_metrics(y_vec, tp, [])
        cur_obj += weight * (0.5 - 0.5 * tb)

    max_k = min(max_questions, len(survivors))
    for step in range(1, max_k + 1):
        best_q: QuestionSpec | None = None
        best_metrics: tuple[float, float, float, float, float] | None = None
        best_obj = -float("inf")
        best_key: tuple[float, float, float, int] | None = None

        cur_ids = [q.id for q in selected]
        for cand in remaining:
            cand_ids = [*cur_ids, cand.id]
            obj, metrics, _ = _eval_weighted_targets(
                cand_ids, splits, X_by_qid, targets, seed, reg_c=reg_c
            )
            auc, brier, _, _, _ = metrics
            key = (
                round(obj, 8),
                round(auc, 8),
                round(-brier, 8),
                -orig_order[cand.id],
            )
            if best_key is None or key > best_key:
                best_key = key
                best_q = cand
                best_metrics = metrics
                best_obj = obj

        assert best_q is not None and best_metrics is not None
        new_auc, new_brier, new_ll, mean_f, std_f = best_metrics
        if step >= 2 and (best_obj - cur_obj) < min_obj_gain:
            break

        selected.append(best_q)
        remaining.remove(best_q)
        forward_rows.append(
            AblationRow(
                stage="forward_step",
                step=step,
                question_id=best_q.id,
                num_questions=len(selected),
                question_ids=[q.id for q in selected],
                cv_auc=round(new_auc, 6),
                cv_brier=round(new_brier, 6),
                cv_logloss=round(new_ll, 6),
                delta_auc=round(new_auc - cur_auc, 6),
                delta_brier=round(new_brier - cur_brier, 6),
                delta_logloss=round(new_ll - cur_ll, 6),
                mean_fold_auc=round(mean_f, 6),
                std_fold_auc=round(std_f, 6),
            )
        )
        cur_auc, cur_brier, cur_ll, cur_obj = new_auc, new_brier, new_ll, best_obj

    return selected, collinear_dropped, single_scores, forward_rows, splits


def _extract_cv_train_targets(
    results_parquet: Path,
    manifest_path: Path,
    flash_model: str,
) -> tuple[list[str], list[tuple[str, np.ndarray, float]], dict[str, str]]:
    res_df = pd.read_parquet(results_parquet)
    required = {"task_id", "split", "group_key", "canonical_model_id", "pass_rate"}
    missing = required - set(res_df.columns)
    if missing:
        raise ValueError(f"Results parquet missing required columns: {sorted(missing)}")

    cv_df = res_df[res_df["split"] == "cv_train"].copy()
    if cv_df.empty:
        raise ValueError("No cv_train rows found in results_parquet")

    cv_task_ids = sorted({str(t) for t in cv_df["task_id"].tolist()})
    if (res_df[res_df["task_id"].isin(cv_task_ids)]["split"] != "cv_train").any():
        raise ValueError(
            "Split leakage detected: cv_train task_id appears in non-cv_train rows"
        )
    assert_no_split_leakage(cv_task_ids, manifest_path, allowed_splits={"cv_train"})

    valid_rows = cv_df.dropna(subset=["canonical_model_id", "pass_rate"]).copy()
    flash_fail_map: dict[str, int] = {}
    strong_pass_map: dict[str, int] = {}
    strong_adv_map: dict[str, int] = {}
    groups: dict[str, str] = {}

    for tid, grp_df in valid_rows.groupby("task_id", sort=True):
        task_id = str(tid)
        grp_vals = grp_df["group_key"].dropna().astype(str).unique().tolist()
        if len(grp_vals) != 1:
            raise ValueError(f"Task {task_id!r} has inconsistent group_key values: {grp_vals}")

        flash_vals = grp_df[grp_df["canonical_model_id"] == flash_model]["pass_rate"].to_numpy(
            dtype=np.float64
        )
        strong_vals = grp_df[grp_df["canonical_model_id"] != flash_model]["pass_rate"].to_numpy(
            dtype=np.float64
        )
        flash_vals = flash_vals[np.isfinite(flash_vals)]
        strong_vals = strong_vals[np.isfinite(strong_vals)]
        if len(flash_vals) == 0 or len(strong_vals) == 0:
            continue

        flash_rate = float(np.mean(flash_vals))
        strong_best = float(np.max(strong_vals))
        flash_fail_map[task_id] = 1 if flash_rate < 0.5 else 0
        strong_pass_map[task_id] = 1 if strong_best >= 0.5 else 0
        strong_adv_map[task_id] = 1 if (strong_best - flash_rate) > 0.0 else 0
        groups[task_id] = grp_vals[0]

    ordered_tids = sorted(flash_fail_map.keys())
    if len(ordered_tids) < 10:
        raise ValueError(f"Insufficient valid cv_train tasks with targets: {len(ordered_tids)}")

    y_fl_fail = np.array([flash_fail_map[tid] for tid in ordered_tids], dtype=np.int64)
    y_sm_pass = np.array([strong_pass_map[tid] for tid in ordered_tids], dtype=np.int64)
    y_adv = np.array([strong_adv_map[tid] for tid in ordered_tids], dtype=np.int64)

    fl_has_both = len(np.unique(y_fl_fail)) >= 2
    sm_has_both = len(np.unique(y_sm_pass)) >= 2
    adv_has_both = len(np.unique(y_adv)) >= 2

    targets: list[tuple[str, np.ndarray, float]] = []
    if fl_has_both and sm_has_both:
        targets = [("flash_fail", y_fl_fail, 0.7), ("strong_pass", y_sm_pass, 0.3)]
    elif fl_has_both:
        targets = [("flash_fail", y_fl_fail, 1.0)]
    elif sm_has_both:
        targets = [("strong_pass", y_sm_pass, 1.0)]
    elif adv_has_both:
        targets = [("strong_advantage", y_adv, 1.0)]
    else:
        raise ValueError("cv_train targets have fewer than 2 classes; cannot compute AUC/CV")

    return ordered_tids, targets, groups


def select_top_questions(
    features_parquet: Path,
    results_parquet: Path,
    manifest_path: Path,
    candidate_questions: list[QuestionSpec],
    max_questions: int = 9,
    corr_threshold: float = 0.90,
    seed: int = 42,
    *,
    flash_model: str = "deepseek-flash",
    n_splits: int = 5,
    reg_c: float = 0.25,
    min_obj_gain: float = 0.005,
    out_questions: Path | None = None,
) -> SelectionOutput:
    """Prune collinear candidates on ``cv_train`` and freeze <=9 questions via grouped CV."""
    if not (1 <= max_questions <= 9):
        raise ValueError(f"max_questions must be in [1, 9], got {max_questions}")
    if not (0.0 < corr_threshold <= 1.0):
        raise ValueError(f"corr_threshold must be in (0, 1], got {corr_threshold}")
    if not candidate_questions:
        raise ValueError("candidate_questions must be non-empty")

    validated_cands: list[QuestionSpec] = []
    seen_qids: set[str] = set()
    for raw_q in candidate_questions:
        q = QuestionSpec.model_validate(raw_q)
        if q.id in seen_qids:
            raise ValueError(f"Duplicate candidate question id: {q.id!r}")
        seen_qids.add(q.id)
        validated_cands.append(q)

    ordered_tids, raw_targets, groups_map = _extract_cv_train_targets(
        results_parquet=results_parquet,
        manifest_path=manifest_path,
        flash_model=flash_model,
    )

    feat_raw = pd.read_parquet(features_parquet)
    if "task_id" not in feat_raw.columns:
        raise ValueError(f"Features parquet {features_parquet} missing 'task_id' column")

    feat_cv = feat_raw[feat_raw["task_id"].isin(ordered_tids)].copy()
    if "split" in feat_cv.columns and (feat_cv["split"] != "cv_train").any():
        raise ValueError("Split leakage detected in features_parquet 'split' column")

    assert_no_split_leakage(
        [str(t) for t in feat_cv["task_id"].tolist()],
        manifest_path,
        allowed_splits={"cv_train"},
    )

    feat_cv = feat_cv.drop_duplicates(subset=["task_id"]).set_index("task_id")
    tid_to_pos = {tid: idx for idx, tid in enumerate(ordered_tids)}
    usable_tids = [tid for tid in ordered_tids if tid in feat_cv.index]
    if len(usable_tids) < 10:
        raise ValueError(
            f"Insufficient cv_train tasks present in features_parquet: {len(usable_tids)}"
        )
    usable_idx = np.array([tid_to_pos[tid] for tid in usable_tids], dtype=np.int64)
    feat_cv = feat_cv.loc[usable_tids].copy()

    required_feat_cols = [
        feature_col_name(q.id, opt) for q in validated_cands for opt in q.options
    ]
    missing_feat_cols = set(required_feat_cols) - set(feat_cv.columns)
    if missing_feat_cols:
        raise ValueError(
            f"Features parquet missing columns for candidate questions: {sorted(missing_feat_cols)[:10]}"
        )

    targets = [(name, arr[usable_idx], weight) for name, arr, weight in raw_targets]
    y = targets[0][1]
    groups = np.array([groups_map[tid] for tid in usable_tids], dtype=object)
    orig_order = {q.id: idx for idx, q in enumerate(validated_cands)}
    X_by_qid = {
        q.id: feat_cv[_question_model_feature_cols(q)].to_numpy(dtype=np.float64)
        for q in validated_cands
    }

    selected, collinear_dropped, single_scores, forward_rows, splits = (
        _run_pruning_and_forward_on_subset(
            candidates=validated_cands,
            orig_order=orig_order,
            feat_subset=feat_cv,
            X_by_qid=X_by_qid,
            targets=targets,
            groups=groups,
            max_questions=max_questions,
            corr_threshold=corr_threshold,
            n_splits=n_splits,
            seed=seed,
            reg_c=reg_c,
            min_obj_gain=min_obj_gain,
        )
    )

    selected_ids = [q.id for q in selected]
    sel_obj, (sel_auc, sel_brier, sel_ll, sel_mean_f, sel_std_f), sel_per_t = (
        _eval_weighted_targets(selected_ids, splits, X_by_qid, targets, seed, reg_c=reg_c)
    )

    ablation_rows: list[AblationRow] = list(forward_rows)

    # Leave-one-out ablation across the frozen subset.
    if len(selected) >= 2:
        for idx, dropped_q in enumerate(selected, start=1):
            kept_ids = [q.id for q in selected if q.id != dropped_q.id]
            _, (loo_auc, loo_brier, loo_ll, mean_f, std_f), _ = _eval_weighted_targets(
                kept_ids, splits, X_by_qid, targets, seed, reg_c=reg_c
            )
            ablation_rows.append(
                AblationRow(
                    stage="leave_one_out",
                    step=idx,
                    removed_question_id=dropped_q.id,
                    num_questions=len(kept_ids),
                    question_ids=kept_ids,
                    cv_auc=round(loo_auc, 6),
                    cv_brier=round(loo_brier, 6),
                    cv_logloss=round(loo_ll, 6),
                    delta_auc=round(loo_auc - sel_auc, 6),
                    delta_brier=round(loo_brier - sel_brier, 6),
                    delta_logloss=round(loo_ll - sel_ll, 6),
                    mean_fold_auc=round(mean_f, 6),
                    std_fold_auc=round(std_f, 6),
                )
            )

    # Baselines: random uniform, prior-only dummy, single-best, all deduped, all raw.
    rng = np.random.default_rng(seed)
    rand_probs = rng.uniform(0.05, 0.95, size=len(y))
    rand_fold_aucs = [
        float(roc_auc_score(y[va], rand_probs[va]))
        for _, va in splits
        if len(np.unique(y[va])) >= 2
    ]
    rand_auc, rand_brier, rand_ll, rand_mean_f, rand_std_f = _compute_metrics(
        y, rand_probs, rand_fold_aucs
    )

    prior_probs = np.zeros(len(y), dtype=np.float64)
    for tr, va in splits:
        prior_probs[va] = float(np.mean(y[tr]))
    prior_auc, prior_brier, prior_ll, _, _ = _compute_metrics(y, prior_probs, [])

    best_single_q = max(
        validated_cands,
        key=lambda q: (
            single_scores[q.id]["weighted_objective"],
            single_scores[q.id]["cv_auc"],
            -single_scores[q.id]["cv_brier"],
            -orig_order[q.id],
        ),
    )
    sb_metrics = single_scores[best_single_q.id]

    survivor_ids = [q.id for q in validated_cands if q.id not in collinear_dropped]
    _, (dedup_auc, dedup_brier, dedup_ll, dedup_mf, dedup_sf), _ = _eval_weighted_targets(
        survivor_ids, splits, X_by_qid, targets, seed, reg_c=reg_c
    )
    all_raw_ids = [q.id for q in validated_cands]
    _, (raw_auc, raw_brier, raw_ll, raw_mf, raw_sf), _ = _eval_weighted_targets(
        all_raw_ids, splits, X_by_qid, targets, seed, reg_c=reg_c
    )

    ablation_rows.extend(
        [
            AblationRow(
                stage="baseline",
                step=0,
                question_id="random_uniform",
                num_questions=0,
                question_ids=[],
                cv_auc=round(rand_auc, 6),
                cv_brier=round(rand_brier, 6),
                cv_logloss=round(rand_ll, 6),
                mean_fold_auc=round(rand_mean_f, 6),
                std_fold_auc=round(rand_std_f, 6),
            ),
            AblationRow(
                stage="baseline",
                step=0,
                question_id="prior_dummy",
                num_questions=0,
                question_ids=[],
                cv_auc=round(prior_auc, 6),
                cv_brier=round(prior_brier, 6),
                cv_logloss=round(prior_ll, 6),
                mean_fold_auc=0.5,
                std_fold_auc=0.0,
            ),
            AblationRow(
                stage="baseline",
                step=1,
                question_id=f"single_best:{best_single_q.id}",
                num_questions=1,
                question_ids=[best_single_q.id],
                cv_auc=sb_metrics["cv_auc"],
                cv_brier=sb_metrics["cv_brier"],
                cv_logloss=sb_metrics["cv_logloss"],
                mean_fold_auc=sb_metrics["mean_fold_auc"],
                std_fold_auc=sb_metrics["std_fold_auc"],
            ),
            AblationRow(
                stage="baseline",
                step=len(survivor_ids),
                question_id="all_deduped_candidates",
                num_questions=len(survivor_ids),
                question_ids=survivor_ids,
                cv_auc=round(dedup_auc, 6),
                cv_brier=round(dedup_brier, 6),
                cv_logloss=round(dedup_ll, 6),
                mean_fold_auc=round(dedup_mf, 6),
                std_fold_auc=round(dedup_sf, 6),
            ),
            AblationRow(
                stage="baseline",
                step=len(all_raw_ids),
                question_id="all_raw_candidates",
                num_questions=len(all_raw_ids),
                question_ids=all_raw_ids,
                cv_auc=round(raw_auc, 6),
                cv_brier=round(raw_brier, 6),
                cv_logloss=round(raw_ll, 6),
                mean_fold_auc=round(raw_mf, 6),
                std_fold_auc=round(raw_sf, 6),
            ),
        ]
    )

    # Strict nested outer CV: inner pruning + selection never touches outer validation fold.
    nested_outer_probs = {t_name: np.zeros(len(y), dtype=np.float64) for t_name, _, _ in targets}
    nested_fold_aucs: list[float] = []
    nested_fold_counts: list[int] = []
    for tr_idx, va_idx in splits:
        inner_feat = feat_cv.iloc[tr_idx]
        inner_targets = [
            (t_name, arr[tr_idx], w) for t_name, arr, w in targets if len(np.unique(arr[tr_idx])) >= 2
        ]
        if not inner_targets:
            inner_targets = [(targets[0][0], targets[0][1][tr_idx], 1.0)]
        inner_groups = groups[tr_idx]
        inner_X = {qid: arr[tr_idx] for qid, arr in X_by_qid.items()}
        inner_sel, _, _, _, _ = _run_pruning_and_forward_on_subset(
            candidates=validated_cands,
            orig_order=orig_order,
            feat_subset=inner_feat,
            X_by_qid=inner_X,
            targets=inner_targets,
            groups=inner_groups,
            max_questions=max_questions,
            corr_threshold=corr_threshold,
            n_splits=max(2, len(splits) - 1),
            seed=seed,
            reg_c=reg_c,
            min_obj_gain=min_obj_gain,
        )
        nested_fold_counts.append(len(inner_sel))
        inner_ids = [q.id for q in inner_sel]
        X_outer_tr = np.hstack([X_by_qid[qid][tr_idx] for qid in inner_ids])
        X_outer_va = np.hstack([X_by_qid[qid][va_idx] for qid in inner_ids])
        if np.isnan(X_outer_tr).any() or np.isnan(X_outer_va).any():
            imp = SimpleImputer(strategy="median")
            X_outer_tr = imp.fit_transform(X_outer_tr)
            X_outer_va = imp.transform(X_outer_va)

        for idx_t, (t_name, arr, _w) in enumerate(targets):
            y_outer_tr = arr[tr_idx]
            if len(np.unique(y_outer_tr)) < 2:
                fold_probs = np.full(len(va_idx), float(np.mean(y_outer_tr)), dtype=np.float64)
            else:
                clf = LogisticRegression(
                    C=reg_c, solver="lbfgs", max_iter=1000, random_state=seed
                )
                clf.fit(X_outer_tr, y_outer_tr)
                fold_probs = clf.predict_proba(X_outer_va)[:, 1]
            nested_outer_probs[t_name][va_idx] = fold_probs
            if idx_t == 0 and len(np.unique(arr[va_idx])) >= 2:
                nested_fold_aucs.append(float(roc_auc_score(arr[va_idx], fold_probs)))

    primary_name = targets[0][0]
    nested_auc, nested_brier, nested_ll, nested_mf, nested_sf = _compute_metrics(
        y, nested_outer_probs[primary_name], nested_fold_aucs
    )

    q_sha256 = compute_questions_sha256(selected)
    cv_summary: dict[str, Any] = {
        "split_used": "cv_train",
        "primary_target": primary_name,
        "targets_used": {t_name: w for t_name, _, w in targets},
        "n_tasks": len(usable_tids),
        "n_positive": int(np.sum(y == 1)),
        "n_negative": int(np.sum(y == 0)),
        "n_groups": int(len(np.unique(groups))),
        "n_folds": len(splits),
        "reg_c": reg_c,
        "min_obj_gain": min_obj_gain,
        "corr_threshold": corr_threshold,
        "max_questions": max_questions,
        "candidate_count": len(validated_cands),
        "post_collinear_count": len(survivor_ids),
        "collinear_dropped_count": len(collinear_dropped),
        "selected_count": len(selected),
        "selected_question_ids": selected_ids,
        "selected_cv_auc": round(sel_auc, 6),
        "selected_cv_brier": round(sel_brier, 6),
        "selected_cv_logloss": round(sel_ll, 6),
        "selected_mean_fold_auc": round(sel_mean_f, 6),
        "selected_std_fold_auc": round(sel_std_f, 6),
        "selected_weighted_objective": round(sel_obj, 6),
        "selected_per_target": {
            k: {mk: round(mv, 6) for mk, mv in v.items()} for k, v in sel_per_t.items()
        },
        "nested_outer_cv_auc": round(nested_auc, 6),
        "nested_outer_cv_brier": round(nested_brier, 6),
        "nested_outer_cv_logloss": round(nested_ll, 6),
        "nested_outer_mean_fold_auc": round(nested_mf, 6),
        "nested_outer_std_fold_auc": round(nested_sf, 6),
        "nested_outer_selected_counts": nested_fold_counts,
        "single_best_question_id": best_single_q.id,
        "single_best_cv_auc": sb_metrics["cv_auc"],
        "single_best_cv_brier": sb_metrics["cv_brier"],
        "random_baseline_cv_auc": round(rand_auc, 6),
        "random_baseline_cv_brier": round(rand_brier, 6),
        "prior_dummy_cv_auc": round(prior_auc, 6),
        "prior_dummy_cv_brier": round(prior_brier, 6),
        "all_deduped_cv_auc": round(dedup_auc, 6),
        "all_deduped_cv_brier": round(dedup_brier, 6),
        "all_raw_cv_auc": round(raw_auc, 6),
        "all_raw_cv_brier": round(raw_brier, 6),
        "seed": seed,
    }
    for t_name, arr, _ in targets:
        if t_name != primary_name:
            t_auc, t_brier, _, _, _ = _compute_metrics(arr, nested_outer_probs[t_name], [])
            cv_summary[f"nested_outer_{t_name}_cv_auc"] = round(t_auc, 6)
            cv_summary[f"nested_outer_{t_name}_cv_brier"] = round(t_brier, 6)

    output = SelectionOutput(
        selected_questions=selected,
        questions_sha256=q_sha256,
        ablation_rows=ablation_rows,
        collinear_dropped=collinear_dropped,
        cv_summary=cv_summary,
        single_question_scores=single_scores,
    )
    if out_questions is not None:
        write_frozen_questions(output, out_questions)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/processed/benchmark_results.parquet"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/dataset_split_manifest.json"),
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("data/processed/candidate_questions.json"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("docs/config.yaml"),
    )
    parser.add_argument(
        "--out-features",
        type=Path,
        default=Path("data/processed/clef_features.parquet"),
    )
    parser.add_argument(
        "--out-questions",
        type=Path,
        default=Path("data/processed/questions.json"),
    )
    parser.add_argument("--clef-report-out", type=Path, default=None)
    parser.add_argument("--max-questions", type=int, default=9)
    parser.add_argument("--corr-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clef-chunk-size", type=int, default=9)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout-sec", type=float, default=30.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--clef-model-slug", type=str, default=None)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--skip-classify", action="store_true")
    args = parser.parse_args(argv)

    candidates = load_candidate_questions_list(args.candidates)

    batch_report: BatchClassifyReport | None = None
    if not args.skip_classify:
        loaded_cfg = load_config(args.config)
        client = JevDecisionClient(
            loaded_cfg.decision_model,
            redact_enabled=True,
            timeout_sec=args.timeout_sec,
            clef_model_slug=args.clef_model_slug,
        )
        batch_report = asyncio.run(
            batch_classify_tasks_with_report(
                parquet_path=args.results,
                questions=candidates,
                client=client,
                out_features=args.out_features,
                merge_existing=not args.no_merge,
                clef_chunk_size=args.clef_chunk_size,
                concurrency=args.concurrency,
                max_attempts=args.max_attempts,
            )
        )
        if args.clef_report_out is not None:
            rep_path = Path(args.clef_report_out)
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(
                batch_report.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
        print(
            f"Clef batch: {batch_report.total_tasks} tasks x {batch_report.total_questions} questions, "
            f"calls={batch_report.logical_requests}, attempts={batch_report.http_attempts}, "
            f"retries={batch_report.retries}, failed={batch_report.failed_requests} "
            f"({batch_report.failure_rate:.4%}), avg_latency={batch_report.avg_latency_ms:.1f}ms, "
            f"est_cost=${batch_report.total_cost_usd:.4f} -> {args.out_features}"
        )

    selection = select_top_questions(
        features_parquet=args.out_features,
        results_parquet=args.results,
        manifest_path=args.manifest,
        candidate_questions=candidates,
        max_questions=args.max_questions,
        corr_threshold=args.corr_threshold,
        seed=args.seed,
        out_questions=args.out_questions,
    )
    summary = selection.cv_summary
    print(
        f"Selection frozen ({summary['selected_count']}/{summary['candidate_count']} questions, "
        f"collinear_dropped={summary['collinear_dropped_count']}, "
        f"cv_auc={summary['selected_cv_auc']:.4f} vs single={summary['single_best_cv_auc']:.4f} "
        f"vs random={summary['random_baseline_cv_auc']:.4f}, "
        f"nested_auc={summary['nested_outer_cv_auc']:.4f}, "
        f"brier={summary['selected_cv_brier']:.4f}, sha256={selection.questions_sha256[:12]}...) "
        f"-> {args.out_questions}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
