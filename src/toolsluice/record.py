"""Recording: wrap a model and its tools so a run is written to a cassette.

The wrappers behave exactly like the things they wrap; they only watch. Fingerprints are taken
from the real, unredacted data, while the text written to the file has secrets removed.
"""

import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from toolsluice.core.canonical import fingerprint
from toolsluice.core.cassette import CassetteWriter
from toolsluice.core.events import FinalEvent, Header, LlmCallEvent, ToolCallEvent
from toolsluice.llm.types import LLMClient, Message, ToolSpec
from toolsluice.tools import Tool


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Recorder:
    """Writes the events of one run to a new cassette file, numbering them as it goes."""

    def __init__(
        self,
        path: Path,
        *,
        agent: str,
        model: str = "",
        seed: int | None = None,
        run_id: str | None = None,
        now: Callable[[], str] = _utc_now,
    ) -> None:
        header = Header(
            run_id=run_id or uuid.uuid4().hex[:12],
            agent=agent,
            model=model,
            seed=seed,
            created=now(),
        )
        self._writer = CassetteWriter(path, header)
        self._seq = 0

    def record_llm_call(self, request: dict[str, Any], response: dict[str, Any]) -> None:
        """Record one model call; the fingerprint is taken from the unredacted request."""
        event = LlmCallEvent(
            seq=self._next_seq(), fp=fingerprint(request), request=request, response=response
        )
        self._writer.append(event)

    def record_tool_call(
        self,
        name: str,
        args: dict[str, Any],
        *,
        ok: bool,
        result: str | None = None,
        error: str | None = None,
    ) -> None:
        """Record one tool call with either its result or its error."""
        event = ToolCallEvent(
            seq=self._next_seq(),
            fp=fingerprint({"name": name, "args": args}),
            name=name,
            args=args,
            ok=ok,
            result=result,
            error=error,
        )
        self._writer.append(event)

    def record_final(self, answer: str, steps: int) -> None:
        """Record the end of the run."""
        self._writer.append(FinalEvent(seq=self._next_seq(), answer=answer, steps=steps))

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def close(self) -> None:
        """Close the cassette file."""
        self._writer.close()

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class RecordingLLM:
    """Wraps a model client and records every call it makes."""

    def __init__(self, inner: LLMClient, recorder: Recorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> Message:
        """Ask the wrapped model, record the exchange, and return its reply unchanged."""
        request = {
            "messages": [asdict(message) for message in messages],
            "tools": [asdict(spec) for spec in tools],
        }
        reply = self._inner.complete(messages, tools)
        self._recorder.record_llm_call(request, asdict(reply))
        return reply


def record_tool(tool: Tool, recorder: Recorder) -> Tool:
    """Return a tool that behaves like ``tool`` but records each call, including failures."""

    def recorded(**args: Any) -> str:
        try:
            result = tool.fn(**args)
        except Exception as exc:
            recorder.record_tool_call(
                tool.name, args, ok=False, error=f"{type(exc).__name__}: {exc}"
            )
            raise
        recorder.record_tool_call(tool.name, args, ok=True, result=result)
        return result

    return Tool(spec=tool.spec, fn=recorded)


def record_tools(tools: Sequence[Tool], recorder: Recorder) -> list[Tool]:
    """Wrap every tool in ``tools`` with recording."""
    return [record_tool(tool, recorder) for tool in tools]
