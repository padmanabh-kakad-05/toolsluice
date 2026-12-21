"""Tests for secret redaction.

Fake secrets are built from parts so no real-looking key sits in the source code.
"""

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from toolsluice.core.redact import REDACTED, redact, redact_text


def _fake_secrets() -> list[str]:
    return [
        "sk-" + "A" * 24,
        "sk-ant-api03-" + "b" * 30,
        "gh" + "p_" + "c" * 36,
        "AK" + "IA" + "ABCDEFGHIJKLMNOP",
        "AI" + "za" + "d" * 35,
        "xox" + "b-" + "1234567890-abcdefghij",
        "Bearer " + "e" * 24,
    ]


@pytest.mark.parametrize("secret", _fake_secrets())
def test_known_secret_shapes_are_removed_from_text(secret: str) -> None:
    cleaned = redact_text(f"before {secret} after")
    assert secret not in cleaned
    assert REDACTED in cleaned
    assert cleaned.startswith("before ")
    assert cleaned.endswith(" after")


KEY_VALUE_EXAMPLES = ["api_key=hunter2hunter2", "password: hunter2", "TOKEN = abc123xyz"]


@pytest.mark.parametrize("text", KEY_VALUE_EXAMPLES)
def test_key_value_secrets_keep_the_name_but_lose_the_value(text: str) -> None:
    cleaned = redact_text(text)
    assert REDACTED in cleaned
    assert "hunter2" not in cleaned
    assert "abc123xyz" not in cleaned
    assert cleaned.split("=")[0].split(":")[0].strip().lower() in {"api_key", "password", "token"}


@pytest.mark.parametrize(
    "text",
    ["The answer is 4", "tokens used: 53", "Please sk-ip this step", "Reset email sent", ""],
)
def test_ordinary_text_is_left_alone(text: str) -> None:
    assert redact_text(text) == text


def test_values_under_secret_looking_keys_are_removed() -> None:
    cleaned = redact({"api_key": "abc", "Authorization": "xyz", "user": "ada"})
    assert cleaned == {"api_key": REDACTED, "Authorization": REDACTED, "user": "ada"}


def test_numbers_under_token_like_keys_are_not_secrets() -> None:
    data = {"max_tokens": 1000, "total_tokens": 53, "token": "s3cr3t"}
    assert redact(data) == {"max_tokens": 1000, "total_tokens": 53, "token": REDACTED}


def test_redaction_goes_through_nested_lists_and_dicts() -> None:
    secret = "sk-" + "Z" * 24
    data = {"messages": [{"content": f"my key is {secret}"}], "n": 1, "ok": True, "x": None}
    cleaned = redact(data)
    assert secret not in str(cleaned)
    assert cleaned["n"] == 1
    assert cleaned["ok"] is True
    assert cleaned["x"] is None


def test_the_original_data_is_not_modified() -> None:
    data = {"api_key": "abc", "items": ["password: hunter2"]}
    redact(data)
    assert data == {"api_key": "abc", "items": ["password: hunter2"]}


@given(st.text())
def test_redacting_twice_gives_the_same_result_as_once(text: str) -> None:
    once = redact_text(text)
    assert redact_text(once) == once


_json_data = st.recursive(
    st.none() | st.integers() | st.text(),
    lambda children: st.lists(children) | st.dictionaries(st.text(), children),
)


@given(_json_data)
def test_redaction_of_any_json_data_is_idempotent(data: Any) -> None:
    once = redact(data)
    assert redact(once) == once
