"""Model interface, message types and the scripted fake model."""

from toolsluice.llm.scripted import ScriptedLLM, ScriptExhaustedError, say, use_tool
from toolsluice.llm.types import LLMClient, Message, Role, ToolCall, ToolSpec

__all__ = [
    "LLMClient",
    "Message",
    "Role",
    "ScriptExhaustedError",
    "ScriptedLLM",
    "ToolCall",
    "ToolSpec",
    "say",
    "use_tool",
]
