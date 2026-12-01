"""Frozen Clef question specification loading and deterministic SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from control_plane.jev_client.client import QuestionSpec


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
