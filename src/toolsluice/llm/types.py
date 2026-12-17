"""Basic data types shared by every model backend.

These are deliberately small and immutable. A conversation is a list of ``Message`` objects;
when the model wants to use a tool, the reply carries a ``ToolCall``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """A request from the model to run one tool with the given arguments."""

    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    """A description of a tool, shown to the model so it knows what it may call."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Message:
    """One entry in a conversation.

    ``tool_call`` is set on an assistant message that asks for a tool to run.
    ``tool_name`` is set on a tool message to say which tool produced the content.
    """

    role: Role
    content: str = ""
    tool_call: ToolCall | None = None
    tool_name: str | None = None


class LLMClient(Protocol):
    """Anything with a matching ``complete`` method can act as the model."""

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> Message:
        """Return the model's next assistant message for the given conversation."""
        ...
