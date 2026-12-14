"""A fake model that replays pre-written replies.

``ScriptedLLM`` lets tests and benchmarks run an agent with no network, no cost and fully
predictable behaviour. It hands out its scripted replies one at a time, in order.
"""

from collections.abc import Sequence
from typing import Any

from toolsluice.llm.types import Message, ToolCall, ToolSpec


class ScriptExhaustedError(RuntimeError):
    """Raised when the model is asked for more replies than were scripted."""


def say(text: str) -> Message:
    """Build an assistant message that gives a plain-text answer."""
    return Message(role="assistant", content=text)


def use_tool(name: str, /, **args: Any) -> Message:
    """Build an assistant message that asks for a tool to be run.

    ``name`` is positional-only so that a tool argument may itself be called ``name``.
    """
    return Message(role="assistant", tool_call=ToolCall(name=name, args=args))


class ScriptedLLM:
    """Returns the scripted replies in order and remembers every conversation it was shown."""

    def __init__(self, replies: Sequence[Message]) -> None:
        for reply in replies:
            if reply.role != "assistant":
                raise ValueError(f"scripted replies must be assistant messages, got {reply.role!r}")
        self._replies = tuple(replies)
        self._next = 0
        self.calls: list[tuple[Message, ...]] = []

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> Message:
        """Return the next scripted reply."""
        # Store a snapshot: the caller may keep appending to its own list afterwards.
        self.calls.append(tuple(messages))
        if self._next >= len(self._replies):
            raise ScriptExhaustedError(
                f"ScriptedLLM was called {self._next + 1} times "
                f"but has only {len(self._replies)} scripted replies"
            )
        reply = self._replies[self._next]
        self._next += 1
        return reply
