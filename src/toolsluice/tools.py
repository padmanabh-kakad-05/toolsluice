"""A tool is a Python function together with the description shown to the model."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from toolsluice.llm.types import ToolSpec


@dataclass(frozen=True)
class Tool:
    """Pairs a ``ToolSpec`` (what the model sees) with the function that does the work."""

    spec: ToolSpec
    fn: Callable[..., str]

    @property
    def name(self) -> str:
        """The tool's name, as the model refers to it."""
        return self.spec.name

    def run(self, args: dict[str, Any]) -> str:
        """Call the function with the given arguments and return its text result.

        Errors are deliberately not caught here: the caller decides how to react to them.
        """
        return self.fn(**args)
