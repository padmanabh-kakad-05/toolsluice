"""Reading and writing cassette files in JSON Lines format.

One JSON object per line: the header first, then one line per event. Every line is written
in canonical form, after secrets have been redacted, and flushed straight away so a crash
loses at most the line being written.
"""

from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Annotated, Any

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from toolsluice.core.canonical import canonical_json
from toolsluice.core.events import AnyEvent, Header
from toolsluice.core.redact import redact

SUPPORTED_SCHEMA_VERSION = 1

_EVENT_ADAPTER: TypeAdapter[AnyEvent] = TypeAdapter(
    Annotated[AnyEvent, Field(discriminator="kind")]
)


class CassetteError(Exception):
    """Raised when a cassette file is damaged or cannot be understood."""


@dataclass(frozen=True)
class Cassette:
    """A cassette read back from disk."""

    header: Header
    events: tuple[AnyEvent, ...]


def _to_line(model: BaseModel) -> str:
    data: Any = redact(model.model_dump(mode="json"))
    return canonical_json(data)


class CassetteWriter:
    """Creates a new cassette file and appends one line per event.

    Refuses to overwrite an existing file (raises ``FileExistsError``).
    """

    def __init__(self, path: Path, header: Header) -> None:
        self._file = path.open("x", encoding="utf-8")
        self._write(header)

    def append(self, event: AnyEvent) -> None:
        """Write one event as a line and flush it to disk."""
        self._write(event)

    def _write(self, model: BaseModel) -> None:
        self._file.write(_to_line(model) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the file."""
        self._file.close()

    def __enter__(self) -> "CassetteWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def read_cassette(path: Path) -> Cassette:
    """Read and validate a cassette; raises ``CassetteError`` naming the offending line."""
    lines = [
        (number, text)
        for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if text.strip()
    ]
    if not lines:
        raise CassetteError("cassette is empty")

    number, text = lines[0]
    header = _parse_header(number, text)
    events: list[AnyEvent] = []
    for number, text in lines[1:]:
        event = _parse_event(number, text)
        if event.seq != len(events):
            raise CassetteError(f"line {number}: expected seq {len(events)}, found {event.seq}")
        events.append(event)
    return Cassette(header=header, events=tuple(events))


def _parse_header(number: int, text: str) -> Header:
    try:
        header = Header.model_validate_json(text)
    except ValidationError as exc:
        raise CassetteError(
            f"line {number}: first line must be a valid header ({_first_error(exc)})"
        ) from exc
    if header.schema_version != SUPPORTED_SCHEMA_VERSION:
        raise CassetteError(f"line {number}: unsupported schema version {header.schema_version}")
    return header


def _parse_event(number: int, text: str) -> AnyEvent:
    try:
        return _EVENT_ADAPTER.validate_json(text)
    except ValidationError as exc:
        raise CassetteError(f"line {number}: {_first_error(exc)}") from exc


def _first_error(exc: ValidationError) -> str:
    return str(exc.errors()[0]["msg"])
