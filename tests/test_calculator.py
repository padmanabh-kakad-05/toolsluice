"""Tests for the safe calculator used by the reference agents."""

import pytest

from toolsluice.reference.calculator import calculator_tool, safe_eval


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2+2", 4),
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("10 / 4", 2.5),
        ("-5 + 2", -3),
        ("2.5 * 2", 5.0),
    ],
)
def test_safe_eval_computes_basic_arithmetic(expression: str, expected: float) -> None:
    assert safe_eval(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').getcwd()",
        "2 ** 10",
        "abs(-3)",
        "x + 1",
        "'hello'",
        "True + 1",
        "",
        "2 +",
    ],
)
def test_safe_eval_rejects_anything_that_is_not_plain_arithmetic(expression: str) -> None:
    with pytest.raises(ValueError):
        safe_eval(expression)


def test_safe_eval_rejects_very_long_expressions() -> None:
    with pytest.raises(ValueError, match="too long"):
        safe_eval("1+" * 200 + "1")


def test_division_by_zero_is_reported_not_hidden() -> None:
    with pytest.raises(ZeroDivisionError):
        safe_eval("1 / 0")


def test_calculator_tool_returns_its_answer_as_text() -> None:
    tool = calculator_tool()
    assert tool.name == "calculate"
    assert tool.run({"expression": "2 + 2"}) == "4"
