"""Canonical JSON and fingerprints.

The same data must always produce the same text, whatever order its dictionary keys were
written in. That text is then hashed into a short fingerprint used to match requests.
"""

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> str:
    """Return one agreed text form of ``value``: sorted keys, no spaces, readable Unicode.

    Raises ``ValueError`` for NaN or infinity and ``TypeError`` for data that is not JSON.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def fingerprint(value: Any) -> str:
    """Return the SHA-256 of the canonical JSON of ``value`` as 64 hex characters."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
