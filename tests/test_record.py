"""Tests for the recorder: runs are written to a cassette without changing the agent."""

from dataclasses import asdict
from pathlib import Path

import pytest

from toolsluice.core.canonical import fingerprint
from toolsluice.core.cassette import read_cassette
from toolsluice.core.events import FinalEvent, LlmCallEvent, ToolCallEvent
from toolsluice.llm import Message, ScriptedLLM, say, use_tool
from toolsluice.record import Recorder, RecordingLLM, record_tools
from toolsluice.reference.agent import AgentResult, StepLimitExceededError, run_agent
from toolsluice.reference.calculator import calculator_tool
from toolsluice.reference.notebook import Notebook, notebook_tools


def _script() -> list[Message]:
    return [use_tool("calculate", expression="2+2"), say("The answer is 4")]


def _recorded_run(
    path: Path, script: list[Message], task: str = "What is 2+2?"
) -> tuple[ScriptedLLM, AgentResult]:
    llm = ScriptedLLM(script)
    with Recorder(path, agent="calc", model="scripted", seed=7) as recorder:
        result = run_agent(
            RecordingLLM(llm, recorder), record_tools([calculator_tool()], recorder), task
        )
        recorder.record_final(result.answer, result.steps)
    return llm, result


def test_recording_does_not_change_what_the_agent_does(tmp_path: Path) -> None:
    plain = run_agent(ScriptedLLM(_script()), [calculator_tool()], "What is 2+2?")
    _, recorded = _recorded_run(tmp_path / "run.jsonl", _script())
    assert recorded == plain


def test_the_cassette_holds_the_run_in_order(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _recorded_run(path, _script())
    cassette = read_cassette(path)
    assert [event.kind for event in cassette.events] == [
        "llm_call",
        "tool_call",
        "llm_call",
        "final",
    ]
    assert [event.seq for event in cassette.events] == [0, 1, 2, 3]
    tool_event = cassette.events[1]
    assert isinstance(tool_event, ToolCallEvent)
    assert (tool_event.name, tool_event.args, tool_event.ok, tool_event.result) == (
        "calculate",
        {"expression": "2+2"},
        True,
        "4",
    )
    final = cassette.events[3]
    assert isinstance(final, FinalEvent)
    assert (final.answer, final.steps) == ("The answer is 4", 2)


def test_the_header_describes_the_run(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with Recorder(path, agent="calc", model="scripted", seed=7, run_id="r-1", now=lambda: "T0"):
        pass
    header = read_cassette(path).header
    assert (header.agent, header.model, header.seed, header.run_id, header.created) == (
        "calc",
        "scripted",
        7,
        "r-1",
        "T0",
    )


def test_a_run_id_is_made_up_when_none_is_given(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with Recorder(path, agent="calc"):
        pass
    assert len(read_cassette(path).header.run_id) == 12


def test_model_call_fingerprints_match_their_requests(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _recorded_run(path, _script())
    for event in read_cassette(path).events:
        if isinstance(event, LlmCallEvent):
            assert event.fp == fingerprint(event.request)


def test_a_failing_tool_is_recorded_and_the_agent_still_sees_the_error(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    script = [use_tool("calculate", expression="1/0"), say("Cannot divide by zero")]
    _, result = _recorded_run(path, script, "What is 1/0?")
    tool_event = read_cassette(path).events[1]
    assert isinstance(tool_event, ToolCallEvent)
    assert tool_event.ok is False
    assert (tool_event.error or "").startswith("ZeroDivisionError")
    assert tool_event.result is None
    assert result.messages[3].content.startswith("Error: ZeroDivisionError")


def test_a_request_for_an_unknown_tool_is_recorded_as_a_model_call_only(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _recorded_run(path, [use_tool("teleport", place="Mars"), say("I cannot do that")])
    kinds = [event.kind for event in read_cassette(path).events]
    assert kinds == ["llm_call", "llm_call", "final"]


def test_secrets_stay_out_of_the_file_but_the_agent_still_sees_them(tmp_path: Path) -> None:
    secret = "sk-" + "R" * 24
    notebook = Notebook()
    notebook.save("key", f"my key is {secret}")
    tools = notebook_tools(notebook)
    llm = ScriptedLLM([use_tool("read_note", title="key"), say("done")])
    path = tmp_path / "run.jsonl"
    with Recorder(path, agent="notes") as recorder:
        result = run_agent(
            RecordingLLM(llm, recorder), record_tools(tools, recorder), "Read my key"
        )
    assert secret not in path.read_text(encoding="utf-8")
    assert secret in result.messages[3].content


def test_fingerprints_are_taken_before_redaction(tmp_path: Path) -> None:
    secret = "sk-" + "S" * 24
    notebook = Notebook()
    notebook.save("key", f"my key is {secret}")
    tools = notebook_tools(notebook)
    llm = ScriptedLLM([use_tool("read_note", title="key"), say("done")])
    path = tmp_path / "run.jsonl"
    with Recorder(path, agent="notes") as recorder:
        run_agent(RecordingLLM(llm, recorder), record_tools(tools, recorder), "Read my key")
    second_call = read_cassette(path).events[2]
    assert isinstance(second_call, LlmCallEvent)
    real_request = {
        "messages": [asdict(message) for message in llm.calls[1]],
        "tools": [asdict(tool.spec) for tool in tools],
    }
    assert second_call.fp == fingerprint(real_request)
    assert second_call.request != real_request


def test_events_written_before_a_crash_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    llm = ScriptedLLM([use_tool("calculate", expression="1+1")] * 3)
    with pytest.raises(StepLimitExceededError):
        with Recorder(path, agent="calc") as recorder:
            run_agent(
                RecordingLLM(llm, recorder),
                record_tools([calculator_tool()], recorder),
                "x",
                max_steps=2,
            )
    kinds = [event.kind for event in read_cassette(path).events]
    assert kinds == ["llm_call", "tool_call", "llm_call", "tool_call"]


def test_an_existing_cassette_is_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with Recorder(path, agent="calc"):
        pass
    with pytest.raises(FileExistsError):
        Recorder(path, agent="calc")
