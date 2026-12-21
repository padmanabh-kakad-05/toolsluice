"""Keeps the example scripts working: they are run for real by the tests."""

import importlib.util
from pathlib import Path
from types import ModuleType

from toolsluice.core.cassette import read_cassette

DEMO = Path(__file__).parent.parent / "examples" / "record_demo.py"


def _load_demo() -> ModuleType:
    spec = importlib.util.spec_from_file_location("record_demo", DEMO)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_recording_demo_writes_two_readable_cassettes(tmp_path: Path) -> None:
    paths = _load_demo().main(tmp_path)
    assert [path.name for path in paths] == ["demo-calculator.jsonl", "demo-notes.jsonl"]
    for path in paths:
        assert len(read_cassette(path).events) > 0


def test_the_demo_never_writes_its_fake_key_to_disk(tmp_path: Path) -> None:
    demo = _load_demo()
    for path in demo.main(tmp_path):
        assert demo.FAKE_KEY not in path.read_text(encoding="utf-8")


def test_the_demo_can_be_run_twice_into_the_same_folder(tmp_path: Path) -> None:
    demo = _load_demo()
    demo.main(tmp_path)
    assert len(demo.main(tmp_path)) == 2
