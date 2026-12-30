"""Tests for replay: a recorded run is re-run from its cassette, offline and exactly."""

import socket
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from toolsluice.core.canonical import fingerprint
from toolsluice.core.cassette import Cassette
from toolsluice.core.events import AnyEvent, FinalEvent, Header, LlmCallEvent, ToolCallEvent
from toolsluice.llm import Message, ScriptedLLM, say, use_tool
from toolsluice.record import Recorder, RecordingLLM, record_tools
from toolsluice.reference.agent import AgentResult, run_agent
from toolsluice.reference.calculator import calculator_tool
from toolsluice.reference.notebook import Notebook, notebook_tools
from toolsluice.replay import (
    Replayer,
    ReplayLLM,
    ReplayMismatchError,
    first_difference,
    replay_tools,
)
from toolsluice.tools import Tool

pytestmark = pytest.mark.usefixtures("block_network")

TASK = "What is 2+2?"


def _record(path: Path, script: list[Message], tools: list[Tool], task: str = TASK) -> AgentResult:
    with Recorder(path, agent="demo") as recorder:
        result = run_agent(
            RecordingLLM(ScriptedLLM(script), recorder), record_tools(tools, recorder), task
        )
        recorder.record_final(result.answer, result.steps)
    return result


def _replay(path: Path, tools: list[Tool], task: str = TASK, **options: Any) -> AgentResult:
    replayer = Replayer.from_file(path)
    result = run_agent(ReplayLLM(replayer), replay_tools(tools, replayer), task, **options)
    replayer.finish(result.answer, result.steps)
    return result


def _calc_script() -> list[Message]:
    return [use_tool("calculate", expression="2+2"), say("The answer is 4")]


def _cassette(*events: AnyEvent) -> Replayer:
    header = Header(run_id="r", agent="demo", created="T0")
    return Replayer(Cassette(header=header, events=tuple(events)))


def _llm(seq: int) -> LlmCallEvent:
    return LlmCallEvent(seq=seq, fp="x", request={"messages": []}, response={"role": "assistant"})


def _tool(seq: int, name: str = "calculate", **extra: Any) -> ToolCallEvent:
    fields: dict[str, Any] = {"args": {"expression": "2+2"}, "ok": True, "result": "4"}
    fields.update(extra)
    return ToolCallEvent(seq=seq, fp="x", name=name, **fields)


def test_the_network_guard_really_blocks() -> None:
    with pytest.raises(RuntimeError, match="blocked"):
        socket.socket()


def test_replay_reproduces_the_recorded_run_exactly(tmp_path: Path) -> None:
    original = _record(tmp_path / "run.jsonl", _calc_script(), [calculator_tool()])
    assert _replay(tmp_path / "run.jsonl", [calculator_tool()]) == original


def test_replay_reproduces_a_failing_tool_exactly(tmp_path: Path) -> None:
    script = [use_tool("calculate", expression="1/0"), say("Cannot divide by zero")]
    original = _record(tmp_path / "run.jsonl", script, [calculator_tool()], "What is 1/0?")
    replayed = _replay(tmp_path / "run.jsonl", [calculator_tool()], "What is 1/0?")
    assert replayed == original
    assert replayed.messages[3].content == "Error: ZeroDivisionError: division by zero"


def test_replay_never_runs_the_real_tools(tmp_path: Path) -> None:
    script = [use_tool("save_note", title="todo", text="buy milk"), say("saved")]
    original = _record(tmp_path / "run.jsonl", script, notebook_tools(Notebook()))
    fresh = Notebook()
    replayed = _replay(tmp_path / "run.jsonl", notebook_tools(fresh))
    assert replayed == original
    assert fresh.write_log == []


def test_a_hundred_replays_are_identical(tmp_path: Path) -> None:
    original = _record(tmp_path / "run.jsonl", _calc_script(), [calculator_tool()])
    expected = fingerprint([asdict(message) for message in original.messages])
    seen = set()
    for _ in range(100):
        result = _replay(tmp_path / "run.jsonl", [calculator_tool()])
        seen.add(fingerprint([asdict(message) for message in result.messages]))
    assert seen == {expected}


def test_a_run_that_contained_a_secret_can_still_be_replayed(tmp_path: Path) -> None:
    secret = "sk-" + "T" * 24
    notebook = Notebook()
    notebook.save("key", f"my key is {secret}")
    script = [use_tool("read_note", title="key"), say("done")]
    _record(tmp_path / "run.jsonl", script, notebook_tools(notebook), "Read my key")
    replayed = _replay(tmp_path / "run.jsonl", notebook_tools(Notebook()), "Read my key")
    assert replayed.answer == "done"
    assert secret not in replayed.messages[3].content
    assert "[REDACTED]" in replayed.messages[3].content


def test_a_changed_task_is_reported_with_a_readable_difference(tmp_path: Path) -> None:
    _record(tmp_path / "run.jsonl", _calc_script(), [calculator_tool()])
    with pytest.raises(ReplayMismatchError, match=r"event 0.*messages\[1\]\.content"):
        _replay(tmp_path / "run.jsonl", [calculator_tool()], "What is 3+3?")


def test_a_changed_system_prompt_is_reported(tmp_path: Path) -> None:
    _record(tmp_path / "run.jsonl", _calc_script(), [calculator_tool()])
    with pytest.raises(ReplayMismatchError, match=r"messages\[0\]\.content"):
        _replay(tmp_path / "run.jsonl", [calculator_tool()], system_prompt="Something else")


def test_a_changed_tool_set_is_reported(tmp_path: Path) -> None:
    _record(tmp_path / "run.jsonl", _calc_script(), [calculator_tool()])
    with pytest.raises(ReplayMismatchError, match=r"tools: recorded 1 items but this run has 0"):
        _replay(tmp_path / "run.jsonl", [])


def test_a_model_call_where_the_recording_has_a_tool_call_is_reported() -> None:
    replayer = _cassette(_tool(0))
    with pytest.raises(
        ReplayMismatchError, match="expects a tool call next, but the agent made a model call"
    ):
        replayer.next_llm_response({"messages": []})


def test_a_tool_call_where_the_recording_has_a_model_call_is_reported() -> None:
    replayer = _cassette(_llm(0))
    with pytest.raises(
        ReplayMismatchError,
        match="expects a model call next, but the agent made a call to tool 'calculate'",
    ):
        replayer.next_tool_result("calculate", {})


def test_a_different_tool_name_is_reported() -> None:
    replayer = _cassette(_tool(0))
    with pytest.raises(
        ReplayMismatchError,
        match="expects tool 'calculate' next, but the agent called 'calculator'",
    ):
        replayer.next_tool_result("calculator", {"expression": "2+2"})


def test_different_tool_arguments_are_reported() -> None:
    replayer = _cassette(_tool(0))
    with pytest.raises(
        ReplayMismatchError, match=r"args.*expression: recorded '2\+2' but this run has '3\+3'"
    ):
        replayer.next_tool_result("calculate", {"expression": "3+3"})


def test_asking_for_more_than_was_recorded_is_reported() -> None:
    with pytest.raises(ReplayMismatchError, match="recording ended after 0 events"):
        _cassette().next_llm_response({"messages": []})


def test_a_recorded_tool_error_comes_back_with_its_original_type_name_and_message() -> None:
    replayer = _cassette(_tool(0, ok=False, result=None, error="ValueError: bad input"))
    with pytest.raises(Exception, match="bad input") as caught:
        replayer.next_tool_result("calculate", {"expression": "2+2"})
    assert type(caught.value).__name__ == "ValueError"


def test_finishing_before_the_recording_ends_is_reported() -> None:
    replayer = _cassette(_llm(0), FinalEvent(seq=1, answer="a", steps=1))
    with pytest.raises(ReplayMismatchError, match="2 more events"):
        replayer.finish("a", 1)


def test_a_different_final_answer_is_reported() -> None:
    replayer = _cassette(FinalEvent(seq=0, answer="a", steps=1))
    with pytest.raises(ReplayMismatchError, match="answer: recorded 'a' but this run has 'b'"):
        replayer.finish("b", 1)


def test_a_recording_without_a_final_event_is_reported() -> None:
    with pytest.raises(ReplayMismatchError, match="no final event"):
        _cassette().finish("a", 1)


@pytest.mark.parametrize(
    ("recorded", "actual", "expected"),
    [
        ({"a": 1}, {"a": 1}, None),
        ({"a": 1}, {"a": 2}, "a: recorded 1 but this run has 2"),
        ({"a": {"b": [1, 2]}}, {"a": {"b": [1, 3]}}, "a.b[1]: recorded 2 but this run has 3"),
        ({"a": 1}, {}, "a: recorded 1 but this run has no such field"),
        ({}, {"a": 1}, "a: this run added 1, which was not recorded"),
        ({"a": [1]}, {"a": [1, 2]}, "a: recorded 1 items but this run has 2"),
        ({"a": 1}, {"a": True}, "a: recorded 1 but this run has True"),
    ],
)
def test_first_difference_names_the_exact_place(
    recorded: dict[str, Any], actual: dict[str, Any], expected: str | None
) -> None:
    assert first_difference(recorded, actual) == expected


def test_long_values_are_shortened_in_differences() -> None:
    message = first_difference({"a": "x" * 500}, {"a": "y"})
    assert message is not None
    assert len(message) < 160
