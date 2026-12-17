"""A calculator tool that evaluates plain arithmetic without using ``eval``.

Python's ``eval`` runs arbitrary code, so it must never be given text that came from a model
or a user. Here the expression is parsed into a syntax tree and only numbers, ``+ - * /``,
unary minus and parentheses are allowed; anything else is rejected.
"""

import ast

from toolsluice.llm.types import ToolSpec
from toolsluice.tools import Tool

MAX_EXPRESSION_LENGTH = 200

Number = int | float


def safe_eval(expression: str) -> Number:
    """Evaluate a basic arithmetic expression, or raise ``ValueError`` if it is not one."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"expression is too long (limit {MAX_EXPRESSION_LENGTH} characters)")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"not a valid arithmetic expression: {expression!r}") from exc
    return _evaluate(tree.body)


def _evaluate(node: ast.expr) -> Number:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return value
        raise ValueError(f"unsupported value: {value!r}")
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


def calculator_tool() -> Tool:
    """Build the ``calculate`` tool."""

    def calculate(expression: str) -> str:
        return str(safe_eval(expression))

    spec = ToolSpec(
        name="calculate",
        description="Evaluate a basic arithmetic expression using + - * / and parentheses.",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    )
    return Tool(spec=spec, fn=calculate)
