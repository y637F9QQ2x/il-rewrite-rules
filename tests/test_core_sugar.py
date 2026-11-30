"""Expansions of double-precision, carry, bit-test, field, split and overflow operations."""

from __future__ import annotations

import random

import pytest

from il_rewrite.core import sugar
from il_rewrite.core.errors import ExprError, ParseError
from il_rewrite.core.evaluate import EvalEnv, compile_expr
from il_rewrite.core.expr import BinOp, Const, Op, UnaryOp, Var
from il_rewrite.core.pattern import parse_expr, parse_pattern
from il_rewrite.core.printer import format_expr


def run(expr, values, width):
    return compile_expr(expr, width)(EvalEnv(values, width))


def signed(value, width):
    value &= (1 << width) - 1
    return value - (1 << width) if value >> (width - 1) else value


RNG = random.Random(5)
SAMPLES = [(RNG.getrandbits(32), RNG.getrandbits(32)) for _ in range(200)] + [(0, 0), (0xFFFFFFFF, 0xFFFFFFFF), (1, 0x80000000)]


@pytest.mark.parametrize("function, reference", [
    (sugar.mulu_dp, lambda a, b: (a * b) & ((1 << 64) - 1)),
    (sugar.muls_dp, lambda a, b: (signed(a, 32) * signed(b, 32)) & ((1 << 64) - 1)),
])
def test_double_precision_products(function, reference):
    a, b = Var("a", 32), Var("b", 32)
    expr = function(a, b, 64)
    for x, y in SAMPLES:
        assert run(expr, {"a": x, "b": y}, 64) == reference(x, y)


def test_double_precision_division():
    a, b = Var("a", 64), Var("b", 32)
    for x, y in SAMPLES:
        if y == 0:
            continue
        dividend = (x << 32) | y
        assert run(sugar.divu_dp(a, b, 32), {"a": dividend, "b": y}, 32) == (dividend // y) & 0xFFFFFFFF
        assert run(sugar.modu_dp(a, b, 32), {"a": dividend, "b": y}, 32) == dividend % y
        sd, sy = signed(dividend, 64), signed(y, 32)
        quotient = abs(sd) // abs(sy) * (1 if (sd < 0) == (sy < 0) else -1)
        assert run(sugar.divs_dp(a, b, 32), {"a": dividend, "b": y}, 32) == quotient & 0xFFFFFFFF
        assert run(sugar.mods_dp(a, b, 32), {"a": dividend, "b": y}, 32) == (sd - quotient * sy) & 0xFFFFFFFF


def test_carries():
    a, b, c = Var("a", 32), Var("b", 32), Var("c", 8)
    for x, y in SAMPLES[:50]:
        for carry in (0, 1):
            values = {"a": x, "b": y, "c": carry}
            assert run(sugar.adc(a, b, c, 32), values, 32) == (x + y + carry) & 0xFFFFFFFF
            assert run(sugar.sbb(a, b, c, 32), values, 32) == (x - y - carry) & 0xFFFFFFFF


@pytest.mark.parametrize("width", [8, 32])
def test_rotations_through_the_carry(width):
    a, n, c = Var("a", width), Var("n", width), Var("c", 8)
    mask = (1 << width) - 1
    for x, _ in SAMPLES[:40]:
        x &= mask
        for amount in range(width + 2):
            for carry in (0, 1):
                value = (carry << width) | x
                k = amount % (width + 1)
                left = ((value << k) | (value >> (width + 1 - k))) & ((1 << (width + 1)) - 1) if k else value
                right = ((value >> k) | (value << (width + 1 - k))) & ((1 << (width + 1)) - 1) if k else value
                values = {"a": x, "n": amount, "c": carry}
                assert run(sugar.rlc(a, n, c, width), values, width) == left & mask
                assert run(sugar.rrc(a, n, c, width), values, width) == right & mask


def test_test_bit_and_overflow():
    a, b = Var("a", 32), Var("b", 32)
    for x, y in SAMPLES:
        bit = y % 32
        assert run(sugar.test_bit(a, b, 32), {"a": x, "b": bit}, 32) == (x >> bit) & 1
        total = signed(x, 32) + signed(y, 32)
        assert run(sugar.add_overflow(a, b, 32), {"a": x, "b": y}, 32) == int(not -(1 << 31) <= total < (1 << 31))


def test_field_and_split():
    x = Var("rax", 64)
    assert run(sugar.field(x, 1, 8), {"rax": 0x1234}, 8) == 0x12
    assert run(sugar.field(x, 0, 32), {"rax": 0x1122334455667788}, 32) == 0x55667788
    assert sugar.field(x, 0, 32) == UnaryOp(Op.LOW_PART, x, 32)
    high, low = Var("edx", 32), Var("eax", 32)
    assert run(sugar.split(high, low, 64), {"edx": 0x11, "eax": 0x22}, 64) == 0x1100000022


@pytest.mark.parametrize("call", [
    lambda: sugar.rlc(Var("a"), Var("n"), Var("c")),
    lambda: sugar.split(Var("h"), Var("l"), 0),
    lambda: sugar.split(Var("h"), Var("l"), 7),
    lambda: sugar.field(Var("x"), -1, 8),
    lambda: sugar.field(Var("x"), True, 8),
    lambda: sugar.divu_dp(Var("a"), Var("b"), 1000),
    lambda: sugar.rrc(Var("a"), Var("n"), Var("c"), 1024),
])
def test_errors(call):
    with pytest.raises(ExprError):
        call()


class TestDsl:
    @pytest.mark.parametrize("text, expected", [
        ("mulu_dp.q(a::32, b::32)", sugar.mulu_dp(Var("a", 32), Var("b", 32), 64)),
        ("divs_dp.d(a::64, b::32)", sugar.divs_dp(Var("a", 64), Var("b", 32), 32)),
        ("adc.d(a, b, c)", sugar.adc(Var("a"), Var("b"), Var("c"), 32)),
        ("rlc.b(a, 1, c)", sugar.rlc(Var("a"), Const(1), Var("c"), 8)),
        ("test_bit(a::32, 3)", sugar.test_bit(Var("a", 32), Const(3), 0)),
        ("add_overflow(a, b)", sugar.add_overflow(Var("a"), Var("b"))),
        ("field.b(rax::64, 1)", sugar.field(Var("rax", 64), 1, 8)),
        ("split.q(edx, eax)", sugar.split(Var("edx"), Var("eax"), 64)),
    ])
    def test_parse(self, text, expected):
        assert parse_expr(text) == expected
        assert parse_expr(format_expr(expected, widths=True)) == expected

    def test_patterns(self):
        pattern = parse_pattern("mulu_dp(?a, ?b)")
        assert pattern == BinOp(Op.MUL, UnaryOp(Op.ZX, parse_pattern("?a")), UnaryOp(Op.ZX, parse_pattern("?b")))

    @pytest.mark.parametrize("text, message", [
        ("mulu_dp(a)", "takes 2 argument"),
        ("field.b(rax, x)", "byte offset"),
        ("field.b(rax, -1)", "byte offset"),
        ("rlc(a, 1, c)", "size suffix"),
        ("split(a, b)", "even size suffix"),
    ])
    def test_errors(self, text, message):
        with pytest.raises(ParseError, match=message):
            parse_expr(text)
