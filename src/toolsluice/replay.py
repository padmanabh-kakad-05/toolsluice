"""Replay: answer an agent's model and tool calls from a cassette, offline and exactly.

``Replayer`` walks through the recorded events in order. Each call the agent makes must match
the next recorded event; if it does not, ``ReplayMismatchError`` says where the first
difference is. Replayed tools never run the real function, so nothing outside the cassette is
touched.
"""

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

from toolsluice.core.canonical import fingerprint
from toolsluice.core.cassette import Cassette, read_cassette
from toolsluice.core.events import FinalEvent, LlmCallEvent, ToolCallEvent
from toolsluice.core.redact import redact
from toolsluice.llm.types import Message, ToolCall, ToolSpec
from toolsluice.tools import Tool

_MAX_SHOWN = 60

EventT = TypeVar("EventT", LlmCallEvent, ToolCallEvent, FinalEvent)

_WHAT = {"llm_call": "a model call", "tool_call": "a tool call", "final": "the end of the run"}


class ReplayMismatchError(Exception):
    """Raised when the agent's behaviour differs from the recording."""


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _MAX_SHOWN else text[: _MAX_SHOWN - 3] + "..."


def first_difference(recorded: Any, actual: Any, path: str = "") -> str | None:
    """Describe the first place where two JSON-like values differ, or return None."""
    where = path or "the data"
    if isinstance(recorded, dict) and isinstance(actual, dict):
        for key in sorted(set(recorded) | set(actual)):
            child = f"{path}.{key}" if path else str(key)
            if key not in actual:
                return f"{child}: recorded {_short(recorded[key])} but this run has no such field"
            if key not in recorded:
                return f"{child}: this run added {_short(actual[key])}, which was not recorded"
            found = first_difference(recorded[key], actual[key], child)
            if found is not None:
                return found
        return None
    if isinstance(recorded, list) and isinstance(actual, list):
        if len(recorded) != len(actual):
            return f"{where}: recorded {len(recorded)} items but this run has {len(actual)}"
        for index, (old, new) in enumerate(zip(recorded, actual, strict=True)):
            found = first_difference(old, new, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if type(recorded) is not type(actual) or recorded != actual:
        return f"{where}: recorded {_short(recorded)} but this run has {_short(actual)}"
    return None


def _recorded_error(text: str) -> Exception:
    """Rebuild an exception with the recorded type name and message."""
    name, _, message = text.partition(": ")
    error_type = type(name or "Exception", (Exception,), {})
    return error_type(message)  # type: ignore[no-any-return]


class Replayer:
    """Hands out the recorded events one at a time, checking each call against them."""

    def __init__(self, cassette: Cassette) -> None:
        self._events = cassette.events
        self._next = 0

    @classmethod
    def from_file(cls, path: Path) -> "Replayer":
        """Load a cassette file and prepare to replay it."""
        return cls(read_cassette(path))

    def _expect(self, kind: type[EventT], what: str) -> EventT:
        if self._next >= len(self._events):
            raise ReplayMismatchError(
                f"the recording ended after {len(self._events)} events, but the agent made {what}"
            )
        event = self._events[self._next]
        if not isinstance(event, kind):
            raise ReplayMismatchError(
                f"event {event.seq}: the recording expects {_WHAT[event.kind]} next, "
                f"but the agent made {what}"
            )
        self._next += 1
        return event

    def next_llm_response(self, request: dict[str, Any]) -> dict[str, Any]:
        """Check a model request against the recording and return the recorded reply."""
        event = self._expect(LlmCallEvent, "a model call")
        if fingerprint(request) != event.fp and redact(request) != event.request:
            detail = first_difference(event.request, redact(request)) or "unknown"
            raise ReplayMismatchError(
                f"event {event.seq} (model call): first difference at {detail}"
            )
        return event.response

    def next_tool_result(self, name: str, args: dict[str, Any]) -> str:
        """Check a tool call against the recording; return its result or re-raise its error."""
        event = self._expect(ToolCallEvent, f"a call to tool {name!r}")
        if event.name != name:
            raise ReplayMismatchError(
                f"event {event.seq}: the recording expects tool {event.name!r} next, "
                f"but the agent called {name!r}"
            )
        if fingerprint({"name": name, "args": args}) != event.fp and redact(args) != event.args:
            detail = first_difference(event.args, redact(args)) or "unknown"
            raise ReplayMismatchError(
                f"event {event.seq} (tool call {name!r}): first difference at args.{detail}"
            )
        if event.ok:
            return event.result if event.result is not None else ""
        raise _recorded_error(event.error or "Exception")

    def finish(self, answer: str, steps: int) -> None:
        """Check that the run ended exactly where the recording ends."""
        if self._next >= len(self._events):
            raise ReplayMismatchError("the recording has no final event to compare with")
        event = self._events[self._next]
        if not isinstance(event, FinalEvent):
            left = len(self._events) - self._next
            raise ReplayMismatchError(
                f"the agent finished, but the recording has {left} more events "
                f"(next is {_WHAT[event.kind]} at event {event.seq})"
            )
        self._next += 1
        detail = first_difference(
            {"answer": event.answer, "steps": event.steps}, {"answer": answer, "steps": steps}
        )
        if detail is not None:
            raise ReplayMismatchError(f"event {event.seq} (final): first difference at {detail}")


def _message_from_dict(data: dict[str, Any]) -> Message:
    call = data.get("tool_call")
    return Message(
        role=data["role"],
        content=data.get("content", ""),
        tool_call=ToolCall(name=call["name"], args=call["args"]) if call else None,
        tool_name=data.get("tool_name"),
    )


class ReplayLLM:
    """A model client that answers from a cassette instead of calling a model."""

    def __init__(self, replayer: Replayer) -> None:
        self._replayer = replayer

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> Message:
        """Check the request against the recording and return the recorded reply."""
        request = {
            "messages": [asdict(message) for message in messages],
            "tools": [asdict(spec) for spec in tools],
        }
        return _message_from_dict(self._replayer.next_llm_response(request))


def replay_tool(tool: Tool, replayer: Replayer) -> Tool:
    """Return a tool with the same description whose function never really runs."""

    def replayed(**args: Any) -> str:
        return replayer.next_tool_result(tool.name, args)

    return Tool(spec=tool.spec, fn=replayed)


def replay_tools(tools: Sequence[Tool], replayer: Replayer) -> list[Tool]:
    """Replace every tool in ``tools`` with its replaying version."""
    return [replay_tool(tool, replayer) for tool in tools]
