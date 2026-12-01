"""Local regex-based outbound secret and credential redactor."""

from __future__ import annotations

import re

# Ordered from multi-line/prefixed formats to generic key-value pairs to prevent double-counting.
_SECRET_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"(?i)\bBearer\s+(?!\[REDACTED)(?:[A-Za-z0-9._~+/=-]{8,})"),
        "Bearer [REDACTED]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])sk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_-])"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])"),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9-])xox[baprs](?:\.[A-Za-z0-9-]+)?-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"(?:cf[au]t_[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{35}|"
            r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
            r"(?![A-Za-z0-9_-])"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)(?<![A-Za-z0-9_])"
            r"((?:(?:openai|anthropic|deepseek|cloudflare|cf|aws|github|slack|x)[_-]?)?"
            r"(?:api[_-]?(?:key|token)|auth[_-]?(?:key|token)|access[_-]?token|refresh[_-]?token|"
            r"secret[_-]?key|client[_-]?secret|private[_-]?key|"
            r"(?:cloudflare|cf)[_-]?(?:api[_-]?)?(?:token|key)|"
            r"aws[_-]?secret[_-]?access[_-]?key|password|passwd))"
            r"([\"']?\s*[:=]\s*)([\"']?)(?!\[REDACTED)([A-Za-z0-9._~+/=-]{12,})\3"
        ),
        r"\1\2\3[REDACTED]\3",
    ),
)

_BARE_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(secret|token)([\"']?\s*[:=]\s*)([\"']?)(?!\[REDACTED)([A-Za-z0-9._~+/=-]{12,})\3"
)


def redact_secrets(text: str) -> tuple[str, int]:
    """Mask common API keys, Bearer tokens, cloud credentials, and PEM private keys.

    Returns ``(cleaned_text, hit_count)``.
    """
    if not text:
        return text, 0

    cleaned = text
    total_hits = 0

    for pattern, replacement in _SECRET_RULES:
        cleaned, count = pattern.subn(replacement, cleaned)
        total_hits += count

    def _replace_bare_assignment(match: re.Match[str]) -> str:
        nonlocal total_hits
        value = match.group(4)
        if not (len(value) >= 20 or any(ch.isdigit() or ch in "._+/=-" for ch in value)):
            return match.group(0)
        total_hits += 1
        return f"{match.group(1)}{match.group(2)}{match.group(3)}[REDACTED]{match.group(3)}"

    cleaned = _BARE_ASSIGNMENT_RE.sub(_replace_bare_assignment, cleaned)
    return cleaned, total_hits
