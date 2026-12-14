"""Tests for ScriptedLLM, a fake model that replays pre-written replies."""

import pytest

from toolsluice.llm import (
    LLMClient,
    Message,
    ScriptedLLM,
    ScriptExhaustedError,
    ToolCall,
    say,
    use_tool,
)


def test_say_builds_a_plain_assistant_message() -> None:
    assert say("hello") == Message(role="assistant", content="hello")


def test_use_tool_builds_an_assistant_message_with_a_tool_call() -> None:
    reply = use_tool("calculate", expression="2+2")
    assert reply.role == "assistant"
    assert reply.tool_call == ToolCall(name="calculate", args={"expression": "2+2"})


def test_use_tool_allows_an_argument_called_name() -> None:
    reply = use_tool("greet", name="Ada")
    assert reply.tool_call == ToolCall(name="greet", args={"name": "Ada"})


def test_returns_scripted_replies_in_order() -> None:
    llm = ScriptedLLM([use_tool("calculate", expression="2+2"), say("The answer is 4")])
    first = llm.complete([Message(role="user", content="What is 2+2?")])
    second = llm.complete([Message(role="user", content="What is 2+2?")])
    assert first.tool_call is not None
    assert second.content == "The answer is 4"


def test_raises_a_clear_error_when_the_script_runs_out() -> None:
    llm = ScriptedLLM([say("only reply")])
    llm.complete([])
    with pytest.raises(ScriptExhaustedError, match="only 1 scripted"):
        llm.complete([])


def test_records_a_snapshot_of_each_conversation() -> None:
    llm = ScriptedLLM([say("one"), say("two")])
    conversation = [Message(role="user", content="hi")]
    llm.complete(conversation)
    conversation.append(Message(role="assistant", content="one"))
    llm.complete(conversation)
    assert len(llm.calls[0]) == 1
    assert len(llm.calls[1]) == 2


def test_rejects_replies_that_are_not_assistant_messages() -> None:
    with pytest.raises(ValueError, match="assistant"):
        ScriptedLLM([Message(role="user", content="I am not the model")])


def test_can_be_used_wherever_an_llm_client_is_expected() -> None:
    client: LLMClient = ScriptedLLM([say("ok")])
    assert client.complete([]).content == "ok"
