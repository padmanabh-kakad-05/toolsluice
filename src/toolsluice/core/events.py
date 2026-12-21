"""The events that make up a recorded run.

A cassette holds one ``Header`` followed by numbered events. Every model is immutable and
rejects unknown fields, so a damaged or hand-edited file is noticed when it is read.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Header(_Event):
    """First line of every cassette: who ran what, and when."""

    kind: Literal["header"] = "header"
    schema_version: int = 1
    run_id: str
    agent: str
    model: str = ""
    seed: int | None = None
    created: str


class LlmCallEvent(_Event):
    """One call to the model: what was asked and what came back."""

    kind: Literal["llm_call"] = "llm_call"
    seq: int
    fp: str
    request: dict[str, Any]
    response: dict[str, Any]


class ToolCallEvent(_Event):
    """One call to a tool: its arguments and either a result or an error."""

    kind: Literal["tool_call"] = "tool_call"
    seq: int
    fp: str
    name: str
    args: dict[str, Any]
    ok: bool
    result: str | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _result_and_error_must_agree_with_ok(self) -> "ToolCallEvent":
        if self.ok and self.error is not None:
            raise ValueError("a successful tool call must not carry an error")
        if not self.ok and self.error is None:
            raise ValueError("a failed tool call must carry an error")
        return self


class FinalEvent(_Event):
    """The end of the run: the agent's final answer."""

    kind: Literal["final"] = "final"
    seq: int
    answer: str
    steps: int


AnyEvent = LlmCallEvent | ToolCallEvent | FinalEvent
