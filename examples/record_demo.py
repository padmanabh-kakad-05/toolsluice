"""Record two scripted agent runs to cassette files and show what was written.

Run it with:  uv run python examples/record_demo.py
"""

from pathlib import Path

from toolsluice.core.cassette import read_cassette
from toolsluice.core.events import AnyEvent, FinalEvent, LlmCallEvent, ToolCallEvent
from toolsluice.llm import ScriptedLLM, say, use_tool
from toolsluice.record import Recorder, RecordingLLM, record_tools
from toolsluice.reference.agent import run_agent
from toolsluice.reference.calculator import calculator_tool
from toolsluice.reference.notebook import Notebook, notebook_tools

# Built from parts so no real-looking key sits in the source code. It is not a real key.
FAKE_KEY = "sk-" + "DEMO" * 6


def describe(event: AnyEvent) -> str:
    """Return a one-line, human-readable summary of an event."""
    if isinstance(event, LlmCallEvent):
        call = event.response.get("tool_call")
        if call:
            return f"model asks for tool {call['name']}"
        return f"model answers {event.response['content']!r}"
    if isinstance(event, ToolCallEvent):
        outcome = f"-> {event.result!r}" if event.ok else f"FAILED: {event.error}"
        return f"tool {event.name}({event.args}) {outcome}"
    if isinstance(event, FinalEvent):
        return f"final answer {event.answer!r} after {event.steps} steps"
    return "unknown event"


def _record_calculator_run(path: Path) -> None:
    llm = ScriptedLLM([use_tool("calculate", expression="12 * (3 + 4)"), say("It is 84.")])
    with Recorder(path, agent="calculator-demo", model="scripted", seed=1) as recorder:
        result = run_agent(
            RecordingLLM(llm, recorder),
            record_tools([calculator_tool()], recorder),
            "What is 12 * (3 + 4)?",
        )
        recorder.record_final(result.answer, result.steps)


def _record_notes_run(path: Path) -> None:
    notebook = Notebook()
    notebook.save("api-notes", f"my key is {FAKE_KEY}")
    llm = ScriptedLLM([use_tool("read_note", title="api-notes"), say("The note mentions a key.")])
    with Recorder(path, agent="notes-demo", model="scripted", seed=1) as recorder:
        result = run_agent(
            RecordingLLM(llm, recorder),
            record_tools(notebook_tools(notebook), recorder),
            "What does my api-notes note say?",
        )
        recorder.record_final(result.answer, result.steps)


def main(output_dir: Path = Path("cassettes")) -> list[Path]:
    """Record both demo runs into ``output_dir`` and print a summary of each cassette."""
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = [
        (output_dir / "demo-calculator.jsonl", _record_calculator_run),
        (output_dir / "demo-notes.jsonl", _record_notes_run),
    ]
    for path, record in runs:
        path.unlink(missing_ok=True)
        record(path)
        cassette = read_cassette(path)
        print(f"\nRecorded {path}")
        print(f"  header: agent={cassette.header.agent} run_id={cassette.header.run_id}")
        for event in cassette.events:
            print(f"  {event.seq}  {describe(event)}")
    key_in_files = any(FAKE_KEY in path.read_text(encoding="utf-8") for path, _ in runs)
    print(f"\nFake key found in any cassette file: {key_in_files}")
    return [path for path, _ in runs]


if __name__ == "__main__":
    main()
