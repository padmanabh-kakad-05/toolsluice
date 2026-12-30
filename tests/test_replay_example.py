"""Keeps the replay demo working; it runs under the network guard, so it is proven offline."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.usefixtures("block_network")

DEMO = Path(__file__).parent.parent / "examples" / "replay_demo.py"


def _load_demo() -> ModuleType:
    spec = importlib.util.spec_from_file_location("replay_demo", DEMO)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_hundred_replays_give_one_distinct_result(tmp_path: Path) -> None:
    distinct, _ = _load_demo().main(tmp_path)
    assert distinct == 1


def test_the_demo_shows_a_readable_mismatch(tmp_path: Path) -> None:
    _, message = _load_demo().main(tmp_path)
    assert "messages[1].content" in message
    assert "What is 99 + 1?" in message
