"""Tests for the Tool wrapper that pairs a description with a Python function."""

import pytest

from toolsluice.llm import ToolSpec
from toolsluice.tools import Tool


def _echo(text: str) -> str:
    return f"echo: {text}"


def _make_echo_tool() -> Tool:
    spec = ToolSpec(
        name="echo",
        description="Repeat the given text",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    )
    return Tool(spec=spec, fn=_echo)


def test_tool_name_comes_from_its_spec() -> None:
    assert _make_echo_tool().name == "echo"


def test_run_calls_the_function_with_the_given_arguments() -> None:
    assert _make_echo_tool().run({"text": "hi"}) == "echo: hi"


def test_run_lets_bad_arguments_raise_instead_of_hiding_them() -> None:
    with pytest.raises(TypeError):
        _make_echo_tool().run({"wrong_argument": "hi"})
