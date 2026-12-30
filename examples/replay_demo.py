"""Record one run, replay it 100 times offline, then show what a mismatch looks like.

Run it with:  uv run python examples/replay_demo.py
"""

from dataclasses import asdict
from pathlib import Path

from toolsluice.core.canonical import fingerprint
from toolsluice.llm import ScriptedLLM, say, use_tool
from toolsluice.record import Recorder, RecordingLLM, record_tools
from toolsluice.reference.agent import AgentResult, run_agent
from toolsluice.reference.calculator import calculator_tool
from toolsluice.replay import Replayer, ReplayLLM, ReplayMismatchError, replay_tools

TASK = "What is 12 * (3 + 4)?"


def _record(path: Path) -> AgentResult:
    llm = ScriptedLLM([use_tool("calculate", expression="12 * (3 + 4)"), say("It is 84.")])
    with Recorder(path, agent="replay-demo", model="scripted", seed=1) as recorder:
        result = run_agent(
            RecordingLLM(llm, recorder), record_tools([calculator_tool()], recorder), TASK
        )
        recorder.record_final(result.answer, result.steps)
    return result


def _replay(path: Path, task: str) -> AgentResult:
    replayer = Replayer.from_file(path)
    result = run_agent(ReplayLLM(replayer), replay_tools([calculator_tool()], replayer), task)
    replayer.finish(result.answer, result.steps)
    return result


def main(output_dir: Path = Path("cassettes")) -> tuple[int, str]:
    """Run the demo; return the number of distinct replay results and the mismatch message."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "demo-replay.jsonl"
    path.unlink(missing_ok=True)

    original = _record(path)
    print(f"Recorded {path}: answer {original.answer!r} in {original.steps} steps")

    results = {
        fingerprint([asdict(message) for message in _replay(path, TASK).messages])
        for _ in range(100)
    }
    same_as_original = fingerprint([asdict(message) for message in original.messages]) in results
    print(
        f"Replayed 100 times: {len(results)} distinct result(s); "
        f"matches the original: {same_as_original}"
    )

    try:
        _replay(path, "What is 99 + 1?")
    except ReplayMismatchError as error:
        message = str(error)
    else:
        message = "no mismatch was reported"
    print(f"Replaying with a different question is refused:\n  {message}")
    return len(results), message


if __name__ == "__main__":
    main()
