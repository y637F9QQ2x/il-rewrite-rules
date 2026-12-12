"""The exception hierarchy and the rendering of parse errors."""

from __future__ import annotations

import pytest

from il_rewrite.core import errors
from il_rewrite.core.errors import (
    ConfigError,
    EvalError,
    ExprError,
    IlRewriteError,
    ParseError,
    PatternError,
    RuleError,
)


@pytest.mark.parametrize("kind, builtin", [
    (ParseError, ValueError), (ExprError, ValueError), (PatternError, ValueError), (RuleError, ValueError),
    (ConfigError, ValueError), (EvalError, ArithmeticError),
])
def test_every_error_derives_from_the_package_base(kind, builtin):
    assert issubclass(kind, IlRewriteError) and issubclass(kind, builtin)
    assert kind.__name__ in errors.__all__


def test_the_exports_are_exactly_the_error_classes():
    assert set(errors.__all__) == {name for name in dir(errors) if name.endswith("Error")}


@pytest.mark.parametrize("args, text", [
    (("bad token", 7, 2, 5), "bad token (line 2, column 5)"),
    (("bad token", 7, 2), "bad token (line 2)"),
    (("bad token", 7), "bad token (offset 7)"),
    (("bad token", None, None, 5), "bad token"),
    (("bad token",), "bad token"),
])
def test_parse_error_rendering(args, text):
    error = ParseError(*args)
    assert str(error) == text and error.message == "bad token"


def test_parse_error_fields_and_line_copy():
    error = ParseError(42, 3)
    assert error.message == "42" and error.position == 3 and error.line is None and error.column is None
    moved = ParseError("unexpected end", 10, None, 4).at_line(12)
    assert isinstance(moved, ParseError) and (moved.position, moved.line, moved.column) == (10, 12, 4)
    assert str(moved) == "unexpected end (line 12, column 4)"
    with pytest.raises(IlRewriteError):
        raise moved
