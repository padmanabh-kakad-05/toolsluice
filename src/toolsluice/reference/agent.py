"""A minimal agent loop: ask the model, run the tool it chooses, repeat until it answers."""

from collections.abc import Sequence
from dataclasses import dataclass

from toolsluice.llm.types import LLMClient, Message, ToolCall
from toolsluice.tools import Tool

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the tools when they help, then give a final answer."
)


class StepLimitExceededError(RuntimeError):
    """Raised when the agent has not produced a final answer within its step budget."""


@dataclass(frozen=True)
class AgentResult:
    """The outcome of one agent run."""

    answer: str
    steps: int
    messages: tuple[Message, ...]


def run_agent(
    llm: LLMClient,
    tools: Sequence[Tool],
    task: str,
    *,
    max_steps: int = 10,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> AgentResult:
    """Run the agent on ``task`` and return its final answer and the full conversation."""
    tools_by_name = {tool.name: tool for tool in tools}
    specs = [tool.spec for tool in tools]
    messages: list[Message] = [
        Message(role="system", content=system_prompt),
        Message(role="user", content=task),
    ]
    for step in range(1, max_steps + 1):
        reply = llm.complete(messages, specs)
        messages.append(reply)
        call = reply.tool_call
        if call is None:
            return AgentResult(answer=reply.content, steps=step, messages=tuple(messages))
        observation = _run_tool(tools_by_name, call)
        messages.append(Message(role="tool", content=observation, tool_name=call.name))
    raise StepLimitExceededError(f"agent did not finish within {max_steps} steps")


def _run_tool(tools_by_name: dict[str, Tool], call: ToolCall) -> str:
    """Run one tool call; problems become text the model can read and react to."""
    tool = tools_by_name.get(call.name)
    if tool is None:
        return f"Error: unknown tool {call.name!r}"
    try:
        return tool.run(call.args)
    except Exception as exc:
        return f"Error: {type(exc).__name__}: {exc}"
