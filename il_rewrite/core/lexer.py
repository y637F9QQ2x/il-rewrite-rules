"""Tokenizer for the rule DSL.

The lexer reads through :class:`CharReader`, a bounds-checked cursor that
returns ``""`` past the end instead of raising, and reports every problem as
a :class:`~.errors.ParseError` carrying the offset, line and column.

Token kinds:

``num``     unsigned integer literal (``value`` holds the int)
``ident``   identifier, optionally with an SSA version suffix (``eax#3``)
``qident``  back-quoted identifier (``value`` holds the unescaped name)
``wild``    wildcard ``?name`` (``value`` holds the name)
``string``  double-quoted string (``value`` holds the unescaped text)
``op``      operator or punctuation
``eof``     end of input
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, List, NamedTuple, Tuple

from .errors import ParseError
from .limits import MAX_LITERAL_DIGITS, MAX_NAME_LENGTH, MAX_OPAQUE_TEXT, MAX_TEXT_LENGTH, MAX_TOKENS, MAX_WIDTH, MAX_WILDCARD_NAME

__all__ = ["CharReader", "Token", "tokenize", "line_col", "IDENT_START", "IDENT_CHARS"]

IDENT_START = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
IDENT_CHARS = IDENT_START | frozenset("0123456789")
_DIGITS = MappingProxyType({
    2: frozenset("01"),
    8: frozenset("01234567"),
    10: frozenset("0123456789"),
    16: frozenset("0123456789abcdefABCDEF"),
})
_WHITESPACE = frozenset(" \t\r\n")

# Longest first, so maximal munch is a simple ordered scan.
_OPERATORS = (
    "=>", "==", "!=", "::", "<<", "<=", ">=", ">>", "&&", "||",
    "+", "-", "*", "/", "%", "&", "|", "^", "~", "(", ")", "[", "]", "{", "}",
    ",", ":", "@", ".", "=", "<", ">", "!",
)
_REJECTED = MappingProxyType({
    "<": "ambiguous comparison '<': write s< (signed) or u< (unsigned)",
    "<=": "ambiguous comparison '<=': write s<= (signed) or u<= (unsigned)",
    ">": "ambiguous comparison '>': write s> (signed) or u> (unsigned)",
    ">=": "ambiguous comparison '>=': write s>= (signed) or u>= (unsigned)",
    ">>": "ambiguous shift '>>': write u>> (logical) or s>> (arithmetic)",
    "/": "ambiguous division '/': write u/ (unsigned) or s/ (signed)",
    "%": "ambiguous remainder '%': write u% (unsigned) or s% (signed)",
    "!": "logical not '!' is not supported; use '~' for bitwise not or '== 0'",
    "&&": "logical and '&&' is not supported; use '&'",
    "||": "logical or '||' is not supported; use '|'",
})
# Suffixes that turn a lone ``s`` or ``u`` into a signed/unsigned operator.
_SIGNED_SUFFIXES = (">>", "<=", ">=", "<", ">", "/", "%")


class Token(NamedTuple):
    kind: str
    text: str
    value: Any
    pos: int


class CharReader:
    """Bounds-checked cursor over a string."""

    __slots__ = ("_text", "_pos", "_end")

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0
        self._end = len(text)

    @property
    def pos(self) -> int:
        return self._pos

    @property
    def eof(self) -> bool:
        return self._pos >= self._end

    def peek(self, offset: int = 0) -> str:
        index = self._pos + offset
        if 0 <= index < self._end:
            return self._text[index]
        return ""

    def startswith(self, prefix: str, offset: int = 0) -> bool:
        index = self._pos + offset
        return 0 <= index <= self._end and self._text.startswith(prefix, index)

    def advance(self, count: int = 1) -> None:
        self._pos = min(self._end, max(self._pos, self._pos + count))

    def take_while(self, allowed: frozenset) -> str:
        start = self._pos
        while self._pos < self._end and self._text[self._pos] in allowed:
            self._pos += 1
        return self._text[start:self._pos]

    def skip_line(self) -> None:
        while self._pos < self._end and self._text[self._pos] != "\n":
            self._pos += 1


def line_col(text: str, pos: int) -> Tuple[int, int]:
    """1-based line and column of offset ``pos`` in ``text``."""
    pos = max(0, min(pos, len(text)))
    line = text.count("\n", 0, pos) + 1
    start = text.rfind("\n", 0, pos) + 1
    return line, pos - start + 1


def _error(text: str, message: str, pos: int) -> ParseError:
    line, column = line_col(text, pos)
    return ParseError(message, pos, line, column)


def tokenize(text: Any, max_tokens: int = MAX_TOKENS) -> List[Token]:
    """Split ``text`` into tokens (the last one is always ``eof``)."""
    if not isinstance(text, str):
        raise ParseError(f"expected text, got {type(text).__name__}")
    if len(text) > MAX_TEXT_LENGTH:
        raise ParseError(f"text is longer than {MAX_TEXT_LENGTH} characters")
    reader = CharReader(text)
    tokens: List[Token] = []
    while True:
        _skip_blank(reader, text)
        if reader.eof:
            tokens.append(Token("eof", "", None, reader.pos))
            return tokens
        if len(tokens) >= max_tokens:
            raise _error(text, f"more than {max_tokens} tokens", reader.pos)
        tokens.append(_next_token(reader, text))


def _skip_blank(reader: CharReader, text: str) -> None:
    while not reader.eof:
        char = reader.peek()
        if char in _WHITESPACE:
            reader.advance()
        elif char == "#":
            reader.skip_line()
        else:
            return


def _next_token(reader: CharReader, text: str) -> Token:
    start = reader.pos
    char = reader.peek()
    if char in _DIGITS[10]:
        return _number(reader, text)
    if char in IDENT_START:
        return _identifier(reader, text)
    if char == "`":
        return _quoted(reader, text, "`", "qident", MAX_NAME_LENGTH, "quoted name")
    if char == '"':
        return _quoted(reader, text, '"', "string", MAX_OPAQUE_TEXT, "string")
    if char == "?":
        reader.advance()
        if reader.peek() not in IDENT_START:
            raise _error(text, "expected a wildcard name after '?'", start)
        name = reader.take_while(IDENT_CHARS)
        if len(name) > MAX_WILDCARD_NAME:
            raise _error(text, f"wildcard name is longer than {MAX_WILDCARD_NAME} characters", start)
        return Token("wild", "?" + name, name, start)
    for operator in _OPERATORS:
        if reader.startswith(operator):
            if operator in _REJECTED:
                raise _error(text, _REJECTED[operator], start)
            reader.advance(len(operator))
            return Token("op", operator, None, start)
    code = ord(char)
    if code < 0x20 or code == 0x7F:
        raise _error(text, f"unexpected control character U+{code:04X}", start)
    raise _error(text, f"unexpected character {char!r}", start)


def _number(reader: CharReader, text: str) -> Token:
    start = reader.pos
    base = 10
    prefix = reader.peek(1).lower() if reader.peek() == "0" else ""
    if prefix in ("x", "b", "o"):
        base = {"x": 16, "b": 2, "o": 8}[prefix]
        reader.advance(2)
    allowed = _DIGITS[base] | {"_"}
    raw = reader.take_while(allowed)
    trailing = reader.peek()
    if trailing and (trailing in IDENT_CHARS):
        raise _error(text, f"invalid digit {trailing!r} in number literal", reader.pos)
    if not raw:
        raise _error(text, "number literal has no digits", start)
    if raw.startswith("_") or raw.endswith("_") or "__" in raw:
        raise _error(text, "misplaced '_' in number literal", start)
    digits = raw.replace("_", "")
    if len(digits) > MAX_LITERAL_DIGITS:
        raise _error(text, "number literal is too long", start)
    if base == 10 and len(digits) > 1 and digits[0] == "0":
        raise _error(text, "decimal literals cannot have leading zeros (use 0o for octal)", start)
    value = int(digits, base)
    if value.bit_length() > MAX_WIDTH:
        raise _error(text, f"number literal does not fit in {MAX_WIDTH} bits", start)
    return Token("num", text[start:reader.pos], value, start)


def _identifier(reader: CharReader, text: str) -> Token:
    start = reader.pos
    char = reader.peek()
    if char in ("s", "u") and reader.peek(1) not in IDENT_CHARS and not reader.startswith("<<", 1):
        for suffix in _SIGNED_SUFFIXES:
            if reader.startswith(suffix, 1):
                reader.advance(1 + len(suffix))
                operator = char + suffix
                return Token("op", operator, None, start)
    name = reader.take_while(IDENT_CHARS)
    if reader.peek() == "#" and reader.peek(1) in _DIGITS[10]:
        reader.advance()
        version = reader.take_while(_DIGITS[10])
        if len(version) > 10:
            raise _error(text, "SSA version is too long", start)
        name = f"{name}#{version}"
    if len(name) > MAX_NAME_LENGTH:
        raise _error(text, f"name is longer than {MAX_NAME_LENGTH} characters", start)
    return Token("ident", name, name, start)


def _quoted(reader: CharReader, text: str, quote: str, kind: str, limit: int, what: str) -> Token:
    start = reader.pos
    reader.advance()
    chars: List[str] = []
    while True:
        if reader.eof:
            raise _error(text, f"unterminated {what}", start)
        char = reader.peek()
        code = ord(char)
        if code < 0x20 or code == 0x7F:
            raise _error(text, f"control character in {what}", reader.pos)
        if 0xD800 <= code <= 0xDFFF:
            raise _error(text, f"unpaired surrogate in {what}", reader.pos)
        if char == quote:
            reader.advance()
            break
        if char == "\\":
            chars.append(_escape(reader, text, quote, what))
        else:
            chars.append(char)
            reader.advance()
        if len(chars) > limit:
            raise _error(text, f"{what} is longer than {limit} characters", start)
    value = "".join(chars)
    if not value and kind == "qident":
        raise _error(text, "quoted name is empty", start)
    for char in value:
        code = ord(char)
        if code < 0x20 or code == 0x7F:
            raise _error(text, f"control character in {what}", start)
    return Token(kind, text[start:reader.pos], value, start)


def _escape(reader: CharReader, text: str, quote: str, what: str) -> str:
    pos = reader.pos
    reader.advance()
    char = reader.peek()
    if char == quote or char == "\\":
        reader.advance()
        return char
    if quote == '"':
        if char in ("x", "u"):
            count = 2 if char == "x" else 4
            reader.advance()
            digits = "".join(reader.peek(i) for i in range(count))
            if len(digits) != count or any(d not in _DIGITS[16] for d in digits):
                raise _error(text, f"invalid \\{char} escape in {what}", pos)
            reader.advance(count)
            code = int(digits, 16)
            if 0xD800 <= code <= 0xDFFF:
                raise _error(text, f"surrogate escape in {what}", pos)
            return chr(code)
    raise _error(text, f"invalid escape in {what}", pos)
