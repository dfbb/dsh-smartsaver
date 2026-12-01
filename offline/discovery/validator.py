"""Schema, count, uniqueness, and near-duplicate validator for P1 candidate questions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from control_plane.jev_client.client import QuestionSpec

_NON_WORD_RE = re.compile(r"[^a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "be",
        "been",
        "being",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "with",
    }
)


def _normalize_prompt(prompt: str) -> str:
    return " ".join(_NON_WORD_RE.sub(" ", prompt.lower()).split())


def _content_signature(prompt: str) -> str:
    tokens = _normalize_prompt(prompt).split()
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return " ".join(filtered) if filtered else " ".join(tokens)


def _load_candidate_items(path: Path) -> list[Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Candidate questions file not found: {file_path}")
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in candidate questions file {file_path}: {exc}") from exc

    if isinstance(raw, dict):
        questions = raw.get("questions")
        if not isinstance(questions, list):
            raise ValueError(
                "Candidate questions dict wrapper must contain a 'questions' list"
            )
        return questions
    if isinstance(raw, list):
        return raw
    raise ValueError("Candidate questions JSON must be a list or {'questions': [...]} object")


def validate_candidate_questions(
    path: Path,
    min_q: int = 30,
    max_q: int = 60,
) -> list[QuestionSpec]:
    """Validate 30-60 candidate Jev/Clef questions, requiring 'unclear' and unique prompts."""
    if min_q < 1 or max_q < min_q:
        raise ValueError(f"Invalid question count bounds: min_q={min_q}, max_q={max_q}")

    items = _load_candidate_items(path)
    if not (min_q <= len(items) <= max_q):
        raise ValueError(
            f"Candidate question count {len(items)} is outside allowed range [{min_q}, {max_q}]"
        )

    validated: list[QuestionSpec] = []
    for idx, item in enumerate(items):
        try:
            spec = QuestionSpec.model_validate(item)
        except ValidationError as exc:
            raise ValueError(f"Candidate question #{idx} failed schema validation: {exc}") from exc
        validated.append(spec)

    seen_ids: dict[str, str] = {}
    seen_exact_prompts: dict[str, str] = {}
    seen_signatures: dict[str, str] = {}

    for spec in validated:
        norm_id = spec.id.lower()
        if norm_id in seen_ids:
            raise ValueError(
                f"Duplicate question id {spec.id!r} (conflicts with {seen_ids[norm_id]!r})"
            )
        seen_ids[norm_id] = spec.id

        norm_prompt = _normalize_prompt(spec.prompt)
        if not norm_prompt:
            raise ValueError(f"Question {spec.id!r} prompt must contain alphanumeric content")
        if norm_prompt in seen_exact_prompts:
            raise ValueError(
                f"Duplicate prompt for question {spec.id!r} "
                f"(matches {seen_exact_prompts[norm_prompt]!r})"
            )
        seen_exact_prompts[norm_prompt] = spec.id

        sig = _content_signature(spec.prompt)
        if sig in seen_signatures:
            raise ValueError(
                f"Near-duplicate prompt for question {spec.id!r} "
                f"(overlaps with {seen_signatures[sig]!r})"
            )
        seen_signatures[sig] = spec.id

    return validated
