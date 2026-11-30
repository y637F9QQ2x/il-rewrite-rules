from __future__ import annotations

import pytest

from il_rewrite.core.errors import ParseError
from il_rewrite.core.lexer import CharReader, line_col, tokenize
from il_rewrite.core.limits import MAX_TEXT_LENGTH


def kinds(text):
    return [(token.kind, token.text) for token in tokenize(text)][:-1]


def values(text):
    return [token.value for token in tokenize(text)][:-1]


class TestTokens:
    def test_operators(self):
        text = "=> == != :: << + - * & | ^ ~ ( ) [ ] { } , : @ . ="
        assert [t for _, t in kinds(text)] == text.split()

    @pytest.mark.parametrize("text, value", [
        ("0", 0), ("7", 7), ("10", 10), ("1_000", 1000), ("0x1F", 31), ("0XfF", 255), ("0b101", 5),
        ("0B1_0", 2), ("0o17", 15), ("0xffff_ffff", 0xFFFFFFFF),
    ])
    def test_numbers(self, text, value):
        tokens = tokenize(text)
        assert tokens[0].kind == "num" and tokens[0].value == value and tokens[0].text == text

    def test_largest_literal(self):
        literal = "0x" + "f" * 256
        assert tokenize(literal)[0].value == (1 << 1024) - 1

    @pytest.mark.parametrize("text", [
        "08", "00", "1__0", "1_", "0x", "0x_f", "0xg", "12abc", "0b2", "0o8", "0x" + "1" + "0" * 256,
        "1" * 1100,
    ])
    def test_bad_numbers(self, text):
        with pytest.raises(ParseError):
            tokenize(text)

    def test_identifiers(self):
        assert kinds("eax rax_1 _tmp eax#12") == [("ident", "eax"), ("ident", "rax_1"), ("ident", "_tmp"), ("ident", "eax#12")]
        assert kinds("eax # note") == [("ident", "eax")]
        assert kinds("eax#note") == [("ident", "eax")]
        with pytest.raises(ParseError):
            tokenize("x" * 129)
        with pytest.raises(ParseError):
            tokenize("x#" + "1" * 11)

    @pytest.mark.parametrize("text, operator", [
        ("s<", "s<"), ("u<", "u<"), ("s<=", "s<="), ("u<=", "u<="), ("s>", "s>"), ("u>", "u>"),
        ("s>=", "s>="), ("u>=", "u>="), ("s>>", "s>>"), ("u>>", "u>>"), ("s/", "s/"), ("u/", "u/"),
        ("s%", "s%"), ("u%", "u%"),
    ])
    def test_signed_operators(self, text, operator):
        assert kinds(f"a {text} b") == [("ident", "a"), ("op", operator), ("ident", "b")]

    def test_s_and_u_as_names(self):
        assert kinds("s << 1") == [("ident", "s"), ("op", "<<"), ("num", "1")]
        assert kinds("s<<1") == [("ident", "s"), ("op", "<<"), ("num", "1")]
        assert kinds("u + s") == [("ident", "u"), ("op", "+"), ("ident", "s")]
        assert kinds("s s< u") == [("ident", "s"), ("op", "s<"), ("ident", "u")]
        assert kinds("sx(u)") == [("ident", "sx"), ("op", "("), ("ident", "u"), ("op", ")")]
        with pytest.raises(ParseError, match="ambiguous comparison"):
            tokenize("us<1")

    def test_quoted_names(self):
        assert values("`cond:0`") == ["cond:0"]
        assert values(r"`a\`b`") == ["a`b"]
        assert values(r"`a\\b`") == ["a\\b"]
        assert values("`é µ`") == ["é µ"]
        for bad in ("`abc", "``", r"`a\nb`", "`a\tb`", "`\ud800`", "`" + "x" * 200 + "`"):
            with pytest.raises(ParseError):
                tokenize(bad)

    def test_strings(self):
        assert values('"abc"') == ["abc"]
        assert values(r'"a\"b\\c"') == ['a"b\\c']
        assert values(r'"\x41é"') == ["Aé"]
        for bad in ('"abc', r'"\q"', r'"\x4"', r'"\x01"', r'"\ud800"', r'"\u12g4"', '"a\nb"', '"' + "x" * 600 + '"'):
            with pytest.raises(ParseError):
                tokenize(bad)

    def test_wildcards(self):
        assert [(t.kind, t.value) for t in tokenize("?x ?y_2 ?_")][:-1] == [("wild", "x"), ("wild", "y_2"), ("wild", "_")]
        for bad in ("?", "? x", "?1", "?" + "x" * 65):
            with pytest.raises(ParseError):
                tokenize(bad)

    def test_comments_and_whitespace(self):
        assert kinds("a # comment\n+\tb\r\n# full line\n") == [("ident", "a"), ("op", "+"), ("ident", "b")]
        assert kinds("") == []
        assert kinds("   # only a comment") == []

    @pytest.mark.parametrize("text, hint", [
        ("a < b", "s< (signed) or u<"), ("a <= b", "s<="), ("a > b", "s>"), ("a >= b", "s>="),
        ("a >> b", "u>> (logical) or s>>"), ("a / b", "u/"), ("a % b", "u%"), ("!a", "logical not"),
        ("a && b", "logical and"), ("a || b", "logical or"),
    ])
    def test_ambiguous_operators_are_rejected(self, text, hint):
        with pytest.raises(ParseError) as info:
            tokenize(text)
        assert hint in str(info.value)

    @pytest.mark.parametrize("text", ["$", "a $ b", "é", "\x00", "a\x01", "\x7f", "'", ";"])
    def test_unexpected_characters(self, text):
        with pytest.raises(ParseError):
            tokenize(text)

    def test_error_positions(self):
        with pytest.raises(ParseError) as info:
            tokenize("a +\n  b $")
        assert (info.value.line, info.value.column, info.value.position) == (2, 5, 8)
        assert "line 2, column 5" in str(info.value)

    def test_limits(self):
        with pytest.raises(ParseError):
            tokenize("a" * (MAX_TEXT_LENGTH + 1))
        with pytest.raises(ParseError):
            tokenize("a + b + c", max_tokens=3)
        assert len(tokenize("a + b", max_tokens=3)) == 4

    @pytest.mark.parametrize("value", [None, 5, b"a + b", ["a"]])
    def test_non_text(self, value):
        with pytest.raises(ParseError):
            tokenize(value)


class TestCharReader:
    def test_bounds(self):
        reader = CharReader("ab")
        assert reader.peek() == "a" and reader.peek(1) == "b" and reader.peek(2) == "" and reader.peek(-1) == ""
        reader.advance(10)
        assert reader.eof and reader.pos == 2 and reader.peek() == ""
        reader.advance(-5)
        assert reader.pos == 2

    def test_helpers(self):
        reader = CharReader("abc123\nxyz")
        assert reader.take_while(frozenset("abc")) == "abc"
        assert reader.startswith("123") and not reader.startswith("124")
        assert not reader.startswith("1", -10)
        reader.skip_line()
        assert reader.peek() == "\n"
        empty = CharReader("")
        assert empty.take_while(frozenset("a")) == "" and empty.eof
        empty.skip_line()
        assert empty.pos == 0

    def test_line_col(self):
        assert line_col("ab\ncd", 0) == (1, 1)
        assert line_col("ab\ncd", 4) == (2, 2)
        assert line_col("ab", 99) == (1, 3)
        assert line_col("ab", -3) == (1, 1)
