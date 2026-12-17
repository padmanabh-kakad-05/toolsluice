"""A tiny notebook environment and the tools that read and write it.

The notebook is the reference agents' stateful "world". Every save is recorded in
``write_log`` so tests and benchmarks can check exactly which side effects happened,
for example whether a note was written twice.
"""

from toolsluice.llm.types import ToolSpec
from toolsluice.tools import Tool


class NoteNotFoundError(LookupError):
    """Raised when a note is read that does not exist."""


class Notebook:
    """Stores notes by title and remembers every write."""

    def __init__(self) -> None:
        self._notes: dict[str, str] = {}
        self.write_log: list[tuple[str, str]] = []

    def save(self, title: str, text: str) -> None:
        """Store ``text`` under ``title``, replacing any earlier note with that title."""
        self._notes[title] = text
        self.write_log.append((title, text))

    def read(self, title: str) -> str:
        """Return the text of the note called ``title``."""
        try:
            return self._notes[title]
        except KeyError:
            raise NoteNotFoundError(f"no note titled {title!r}") from None


def notebook_tools(notebook: Notebook) -> list[Tool]:
    """Build the ``save_note`` and ``read_note`` tools, both working on ``notebook``."""

    def save_note(title: str, text: str) -> str:
        notebook.save(title, text)
        return f"Saved note {title!r}"

    def read_note(title: str) -> str:
        return notebook.read(title)

    save_spec = ToolSpec(
        name="save_note",
        description="Save a note with a title. Saving the same title again replaces it.",
        parameters={
            "type": "object",
            "properties": {"title": {"type": "string"}, "text": {"type": "string"}},
            "required": ["title", "text"],
        },
    )
    read_spec = ToolSpec(
        name="read_note",
        description="Read the text of a saved note by its title.",
        parameters={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    )
    return [Tool(spec=save_spec, fn=save_note), Tool(spec=read_spec, fn=read_note)]
