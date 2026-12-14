"""Tests for the basic message types shared by every model backend."""

import dataclasses

import pytest

from toolsluice.llm import Message, ToolCall, ToolSpec


def test_tool_call_holds_name_and_args() -> None:
    call = ToolCall(name="calculate", args={"expression": "2+2"})
    assert call.name == "calculate"
    assert call.args == {"expression": "2+2"}


def test_message_defaults_to_plain_text_without_tool_call() -> None:
    msg = Message(role="user", content="hello")
    assert msg.content == "hello"
    assert msg.tool_call is None
    assert msg.tool_name is None


def test_message_is_immutable() -> None:
    msg = Message(role="user", content="hello")
    with pytest.raises(dataclasses.FrozenInstanceError):
        msg.content = "changed"  # type: ignore[misc]


def test_tool_spec_describes_a_tool() -> None:
    spec = ToolSpec(
        name="calculate",
        description="Evaluate arithmetic",
        parameters={"type": "object"},
    )
    assert spec.name == "calculate"
