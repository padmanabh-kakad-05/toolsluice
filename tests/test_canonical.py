"""Tests for canonical JSON and fingerprints."""

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from toolsluice.core.canonical import canonical_json, fingerprint


def test_key_order_does_not_change_the_text() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_output_is_compact_and_sorted() -> None:
    assert canonical_json({"b": [1, 2], "a": "x"}) == '{"a":"x","b":[1,2]}'


def test_non_ascii_text_is_kept_readable() -> None:
    assert canonical_json({"name": "café"}) == '{"name":"café"}'


def test_list_order_matters() -> None:
    assert canonical_json([1, 2]) != canonical_json([2, 1])


def test_different_data_gives_different_fingerprints() -> None:
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})


def test_fingerprint_is_64_hex_characters() -> None:
    fp = fingerprint({"a": 1})
    assert len(fp) == 64
    assert all(c in "0123456789abcdef" for c in fp)


def test_fingerprint_has_a_known_value() -> None:
    # SHA-256 of the text {"a":1}; guards against accidental changes to the recipe.
    expected = "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"
    assert fingerprint({"a": 1}) == expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": bad})


def test_data_that_is_not_json_is_rejected() -> None:
    with pytest.raises(TypeError):
        canonical_json({"x": object()})


def _reversed_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reversed_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed_keys(item) for item in value]
    return value


_json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(),
    lambda children: st.lists(children) | st.dictionaries(st.text(), children),
)


@given(_json_values)
def test_reordering_dictionary_keys_never_changes_the_fingerprint(value: Any) -> None:
    assert fingerprint(value) == fingerprint(_reversed_keys(value))
