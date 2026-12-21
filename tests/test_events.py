"""Tests for the recorded event models."""

import pytest
from pydantic import ValidationError

from toolsluice.core.events import FinalEvent, Header, LlmCallEvent, ToolCallEvent


def test_header_has_sensible_defaults() -> None:
    header = Header(run_id="r1", agent="demo", created="2027-01-05T10:00:00Z")
    assert header.kind == "header"
    assert header.schema_version == 1
    assert header.seed is None
    assert header.model == ""


def test_events_know_their_kind() -> None:
    llm = LlmCallEvent(seq=0, fp="f", request={}, response={})
    tool = ToolCallEvent(seq=1, fp="f", name="calculate", args={}, ok=True, result="4")
    final = FinalEvent(seq=2, answer="4", steps=2)
    assert (llm.kind, tool.kind, final.kind) == ("llm_call", "tool_call", "final")


def test_events_are_immutable() -> None:
    final = FinalEvent(seq=0, answer="4", steps=1)
    with pytest.raises(ValidationError):
        final.answer = "5"


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        FinalEvent.model_validate({"seq": 0, "answer": "4", "steps": 1, "surprise": True})


def test_a_successful_tool_call_must_not_carry_an_error() -> None:
    with pytest.raises(ValidationError, match="successful"):
        ToolCallEvent(seq=0, fp="f", name="t", args={}, ok=True, result="x", error="boom")


def test_a_failed_tool_call_must_carry_an_error() -> None:
    with pytest.raises(ValidationError, match="failed"):
        ToolCallEvent(seq=0, fp="f", name="t", args={}, ok=False)


def test_a_failed_tool_call_records_the_error_text() -> None:
    event = ToolCallEvent(seq=0, fp="f", name="t", args={}, ok=False, error="ZeroDivisionError: x")
    assert event.error == "ZeroDivisionError: x"
    assert event.result is None
