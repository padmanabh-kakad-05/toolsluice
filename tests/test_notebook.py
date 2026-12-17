"""Tests for the notebook tools: a small stateful environment with side effects."""

import pytest

from toolsluice.llm import ScriptedLLM, say, use_tool
from toolsluice.reference.agent import run_agent
from toolsluice.reference.notebook import Notebook, NoteNotFoundError, notebook_tools


def test_saved_notes_can_be_read_back() -> None:
    notebook = Notebook()
    notebook.save("todo", "buy milk")
    assert notebook.read("todo") == "buy milk"


def test_saving_again_replaces_the_text() -> None:
    notebook = Notebook()
    notebook.save("todo", "buy milk")
    notebook.save("todo", "buy bread")
    assert notebook.read("todo") == "buy bread"


def test_reading_a_missing_note_raises_a_clear_error() -> None:
    with pytest.raises(NoteNotFoundError, match="no note titled 'ghost'"):
        Notebook().read("ghost")


def test_every_save_is_logged_even_when_it_overwrites() -> None:
    notebook = Notebook()
    notebook.save("todo", "buy milk")
    notebook.save("todo", "buy milk")
    assert notebook.write_log == [("todo", "buy milk"), ("todo", "buy milk")]


def test_the_tools_share_one_notebook() -> None:
    notebook = Notebook()
    save_tool, read_tool = notebook_tools(notebook)
    assert save_tool.name == "save_note"
    assert read_tool.name == "read_note"
    assert save_tool.run({"title": "todo", "text": "buy milk"}) == "Saved note 'todo'"
    assert read_tool.run({"title": "todo"}) == "buy milk"


def test_an_agent_can_save_and_then_read_a_note() -> None:
    notebook = Notebook()
    llm = ScriptedLLM(
        [
            use_tool("save_note", title="todo", text="buy milk"),
            use_tool("read_note", title="todo"),
            say("Your note says: buy milk"),
        ]
    )
    result = run_agent(llm, notebook_tools(notebook), "Remember to buy milk, then read it back")
    assert result.answer == "Your note says: buy milk"
    assert notebook.write_log == [("todo", "buy milk")]


def test_a_missing_note_reaches_the_model_as_an_error_message() -> None:
    llm = ScriptedLLM([use_tool("read_note", title="ghost"), say("There is no such note")])
    result = run_agent(llm, notebook_tools(Notebook()), "Read the note called ghost")
    assert result.messages[3].content == "Error: NoteNotFoundError: no note titled 'ghost'"
