"""Exception hierarchy of the IL Rewrite Rules core.

Every error the core raises on purpose derives from :class:`IlRewriteError`.
Parsers raise :class:`ParseError` only; they never let ``IndexError``,
``RecursionError``, ``MemoryError`` or similar escape on malformed input.
"""

from __future__ import annotations

from typing import Optional

__all__ = [
    "IlRewriteError",
    "ParseError",
    "ExprError",
    "PatternError",
    "RuleError",
    "EvalError",
    "ConfigError",
    "VerificationStoppedError",
]


class IlRewriteError(Exception):
    """Base class of every error raised on purpose by this package."""


class ParseError(IlRewriteError, ValueError):
    """Malformed text (DSL, rule file or persisted state).

    ``position`` is a 0-based character offset into the parsed text, ``line``
    and ``column`` are 1-based.  Any of them may be ``None`` when unknown.
    """

    def __init__(
        self,
        message: str,
        position: Optional[int] = None,
        line: Optional[int] = None,
        column: Optional[int] = None,
    ) -> None:
        self.message = str(message)
        self.position = position
        self.line = line
        self.column = column
        super().__init__(self._render())

    def _render(self) -> str:
        if self.line is not None and self.column is not None:
            return f"{self.message} (line {self.line}, column {self.column})"
        if self.line is not None:
            return f"{self.message} (line {self.line})"
        if self.position is not None:
            return f"{self.message} (offset {self.position})"
        return self.message

    def at_line(self, line: int) -> "ParseError":
        """Return a copy of this error that reports ``line`` as its line number."""
        return ParseError(self.message, self.position, line, self.column)


class ExprError(IlRewriteError, ValueError):
    """An expression node was constructed with invalid fields or exceeds a limit."""


class PatternError(IlRewriteError, ValueError):
    """A pattern is inconsistent (conflicting wildcard kinds, bad constraint references...)."""


class RuleError(IlRewriteError, ValueError):
    """A rewrite rule is invalid (unbound replacement wildcard, bare wildcard pattern...)."""


class EvalError(IlRewriteError, ArithmeticError):
    """Evaluation is undefined (division by zero, signed overflow on division...)."""


class ConfigError(IlRewriteError, ValueError):
    """An argument or configuration value is out of range."""


class VerificationStoppedError(IlRewriteError):
    """A rule check stopped before it finished, so it has no verdict.

    ``cancelled`` is ``True`` when the caller's stop signal fired (checking
    again later may finish) and ``False`` when the work budget ran out (the
    same check would run out again).
    """

    def __init__(self, message: str, cancelled: bool = True) -> None:
        self.cancelled = bool(cancelled)
        super().__init__(str(message))
