"""Tests for the minimal agent loop."""

import pytest

from toolsluice.llm import Message, ScriptedLLM, say, use_tool
from toolsluice.reference.agent import StepLimitExceededError, run_agent
from toolsluice.reference.calculator import calculator_tool


def test_answers_directly_when_the_model_gives_a_plain_answer() -> None:
    llm = ScriptedLLM([say("Hello!")])
    result = run_agent(llm, [calculator_tool()], "Say hello")
    assert result.answer == "Hello!"
    assert result.steps == 1


def test_runs_a_requested_tool_and_then_returns_the_final_answer() -> None:
    llm = ScriptedLLM([use_tool("calculate", expression="2+2"), say("The answer is 4")])
    result = run_agent(llm, [calculator_tool()], "What is 2+2?")
    assert result.answer == "The answer is 4"
    assert result.steps == 2


def test_conversation_records_every_turn_in_order() -> None:
    llm = ScriptedLLM([use_tool("calculate", expression="2+2"), say("4")])
    result = run_agent(llm, [calculator_tool()], "What is 2+2?")
    roles = [message.role for message in result.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert result.messages[1] == Message(role="user", content="What is 2+2?")
    assert result.messages[3] == Message(role="tool", content="4", tool_name="calculate")


def test_model_is_shown_the_growing_conversation_on_each_step() -> None:
    llm = ScriptedLLM([use_tool("calculate", expression="2+2"), say("4")])
    run_agent(llm, [calculator_tool()], "What is 2+2?")
    assert len(llm.calls[0]) == 2
    assert len(llm.calls[1]) == 4


def test_tool_errors_are_reported_to_the_model_as_text() -> None:
    llm = ScriptedLLM([use_tool("calculate", expression="1/0"), say("Cannot divide by zero")])
    result = run_agent(llm, [calculator_tool()], "What is 1/0?")
    tool_message = result.messages[3]
    assert tool_message.role == "tool"
    assert tool_message.content.startswith("Error: ZeroDivisionError")
    assert result.answer == "Cannot divide by zero"


def test_unknown_tools_are_reported_to_the_model_as_text() -> None:
    llm = ScriptedLLM([use_tool("teleport", place="Mars"), say("I cannot do that")])
    result = run_agent(llm, [calculator_tool()], "Take me to Mars")
    assert result.messages[3].content == "Error: unknown tool 'teleport'"
    assert result.answer == "I cannot do that"


def test_stops_with_an_error_when_the_step_limit_is_reached() -> None:
    llm = ScriptedLLM([use_tool("calculate", expression="1+1")] * 3)
    with pytest.raises(StepLimitExceededError, match="3 steps"):
        run_agent(llm, [calculator_tool()], "Never finish", max_steps=3)
