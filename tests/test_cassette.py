"""Tests for writing and reading cassette files (JSON Lines)."""

import json
from pathlib import Path

import pytest

from toolsluice.core.canonical import canonical_json
from toolsluice.core.cassette import CassetteError, CassetteWriter, read_cassette
from toolsluice.core.events import FinalEvent, Header, LlmCallEvent, ToolCallEvent
from toolsluice.core.redact import REDACTED

HEADER = Header(run_id="r1", agent="demo", created="2027-01-05T10:00:00Z")


def _events() -> list[LlmCallEvent | ToolCallEvent | FinalEvent]:
    return [
        LlmCallEvent(seq=0, fp="a" * 64, request={"messages": []}, response={"content": "hi"}),
        ToolCallEvent(
            seq=1, fp="b" * 64, name="calculate", args={"expression": "2+2"}, ok=True, result="4"
        ),
        FinalEvent(seq=2, answer="4", steps=2),
    ]


def _write(path: Path, events: list[LlmCallEvent | ToolCallEvent | FinalEvent]) -> None:
    with CassetteWriter(path, HEADER) as writer:
        for event in events:
            writer.append(event)


def test_a_written_cassette_reads_back_identically(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, _events())
    cassette = read_cassette(path)
    assert cassette.header == HEADER
    assert list(cassette.events) == _events()


def test_the_file_is_json_lines_with_the_header_first(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, _events())
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert json.loads(lines[0])["kind"] == "header"
    assert [json.loads(line)["kind"] for line in lines[1:]] == ["llm_call", "tool_call", "final"]


def test_every_line_is_in_canonical_form(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, _events())
    for line in path.read_text(encoding="utf-8").splitlines():
        assert line == canonical_json(json.loads(line))


def test_secrets_never_reach_the_file(tmp_path: Path) -> None:
    secret = "sk-" + "Q" * 24
    path = tmp_path / "run.jsonl"
    event = LlmCallEvent(seq=0, fp="a" * 64, request={"text": f"key {secret}"}, response={})
    _write(path, [event])
    assert secret not in path.read_text(encoding="utf-8")
    assert REDACTED in path.read_text(encoding="utf-8")


def test_an_existing_cassette_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, [])
    with pytest.raises(FileExistsError):
        CassetteWriter(path, HEADER)


def test_events_are_written_to_disk_as_they_happen(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with CassetteWriter(path, HEADER) as writer:
        writer.append(FinalEvent(seq=0, answer="4", steps=1))
        assert len(read_cassette(path).events) == 1


def test_a_cassette_with_only_a_header_has_no_events(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, [])
    assert read_cassette(path).events == ()


def test_an_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(CassetteError, match="empty"):
        read_cassette(path)


def test_the_first_line_must_be_the_header(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text('{"kind":"final","seq":0,"answer":"4","steps":1}\n', encoding="utf-8")
    with pytest.raises(CassetteError, match="line 1"):
        read_cassette(path)


def test_invalid_json_is_reported_with_its_line_number(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, _events())
    with path.open("a", encoding="utf-8") as handle:
        handle.write("this is not json\n")
    with pytest.raises(CassetteError, match="line 5"):
        read_cassette(path)


def test_an_unknown_event_kind_is_reported_with_its_line_number(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, [])
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"kind":"mystery","seq":0}\n')
    with pytest.raises(CassetteError, match="line 2"):
        read_cassette(path)


def test_a_gap_in_sequence_numbers_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _write(path, [FinalEvent(seq=0, answer="a", steps=1), FinalEvent(seq=2, answer="b", steps=1)])
    with pytest.raises(CassetteError, match="expected seq 1"):
        read_cassette(path)


def test_an_unsupported_schema_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    header = HEADER.model_copy(update={"schema_version": 2})
    with CassetteWriter(path, header):
        pass
    with pytest.raises(CassetteError, match="schema version 2"):
        read_cassette(path)
