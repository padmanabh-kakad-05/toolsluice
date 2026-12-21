"""Secret redaction.

Nothing that looks like a credential may be written to a cassette. This is a best-effort,
pattern-based filter: it removes common key formats, ``name=value`` secrets and values stored
under secret-looking keys. It cannot recognise every possible secret (for example one that
has been encoded or split up), so cassettes should still be reviewed before being shared.
"""

import re
from typing import Any

REDACTED = "[REDACTED]"

# Whole-match patterns: the entire match is replaced.
_TOKEN_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),  # OpenAI- and Anthropic-style keys
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),  # GitHub tokens
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key ids
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),  # Google API keys
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),  # Slack tokens
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=\-]{16,}"),  # HTTP bearer tokens
]

# "name = value" style: keep the name and separator, replace only the value.
_KEY_VALUE = re.compile(r"(?i)\b(api[_-]?key|secret|token|password)(\s*[:=]\s*)(\S+)")

# Dictionary keys whose string values are always treated as secret.
_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|secret|token|password|passwd|authorization|credential)")


def redact_text(text: str) -> str:
    """Return ``text`` with credential-like substrings replaced by ``[REDACTED]``."""
    for pattern in _TOKEN_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return _KEY_VALUE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


def redact(value: Any) -> Any:
    """Return a redacted copy of JSON-like data; the original is never modified."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: _redact_entry(key, item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [redact(item) for item in value]
    return value


def _redact_entry(key: Any, item: Any) -> Any:
    if isinstance(key, str) and isinstance(item, str) and _SECRET_KEY.search(key):
        return REDACTED
    return redact(item)
