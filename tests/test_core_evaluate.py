"""Evaluation semantics.

Known-answer vectors come from the definitions the evaluator implements:
C11 6.5.5 for division (quotient truncated toward zero, ``(a/b)*b + a%b == a``),
the Intel SDM (Vol. 2B) descriptions of SAL/SHR/SAR/ROL/ROR for in-range shift
amounts, and two's-complement arithmetic.  Every operation is also checked
against an independent reference written differently from the implementation.
"""

from __future__ import annotations

import random

import pytest

from il_rewrite.core.errors import ConfigError, EvalError
from il_rewrite.core.evaluate import EvalEnv, binary_value, compile_expr, effective_width, evaluate, unary_value
from il_rewrite.core.expr import SHIFT_OPS, UNARY_OPS, BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.limits import MAX_WIDTH
from il_rewrite.core.pattern import WildExpr, parse_expr, parse_pattern


def binop(op, x, y, width):
    if op in SHIFT_OPS:  # the amount has its own (wider) width, as in MLIL
        return evaluate(BinOp(op, Const(x, width), Const(y, max(16, width)), width), {}, 64)
    return evaluate(BinOp(op, Const(x, width), Const(y, width), width), {}, width)


KNOWN = [
    # (op, a, b, width, expected)
    (Op.ADD, 0xFF, 1, 8, 0x00),
    (Op.ADD, 0x7F, 1, 8, 0x80),
    (Op.SUB, 0, 1, 8, 0xFF),
    (Op.MUL, 0x10, 0x10, 8, 0x00),
    (Op.MUL, 0xFFFF, 0xFFFF, 16, 0x0001),
    (Op.DIVU, 200, 7, 8, 28),
    (Op.MODU, 200, 7, 8, 4),
    (Op.DIVS, 0xF9, 2, 8, 0xFD),     # -7 / 2 == -3
    (Op.MODS, 0xF9, 2, 8, 0xFF),     # -7 % 2 == -1
    (Op.DIVS, 7, 0xFE, 8, 0xFD),     # 7 / -2 == -3
    (Op.MODS, 7, 0xFE, 8, 1),        # 7 % -2 == 1
    (Op.DIVS, 0xF9, 0xFE, 8, 3),     # -7 / -2 == 3
    (Op.MODS, 0xF9, 0xFE, 8, 0xFF),  # -7 % -2 == -1
    (Op.AND, 0xF0, 0x3C, 8, 0x30),
    (Op.OR, 0xF0, 0x0F, 8, 0xFF),
    (Op.XOR, 0xFF, 0x0F, 8, 0xF0),
    (Op.LSL, 0x81, 1, 8, 0x02),
    (Op.LSL, 0x01, 7, 8, 0x80),
    (Op.LSL, 0x01, 8, 8, 0x00),
    (Op.LSL, 0x01, 255, 8, 0x00),
    (Op.LSR, 0x81, 1, 8, 0x40),
    (Op.LSR, 0x81, 8, 8, 0x00),
    (Op.ASR, 0x81, 1, 8, 0xC0),
    (Op.ASR, 0x81, 7, 8, 0xFF),
    (Op.ASR, 0x81, 100, 8, 0xFF),
    (Op.ASR, 0x41, 100, 8, 0x00),
    (Op.ROL, 0x81, 1, 8, 0x03),
    (Op.ROR, 0x81, 1, 8, 0xC0),
    (Op.ROL, 0x81, 8, 8, 0x81),
    (Op.ROL, 0x81, 9, 8, 0x03),
    (Op.ROR, 0x12345678, 8, 32, 0x78123456),
    (Op.ROL, 0x8000000000000000, 1, 64, 0x0000000000000001),
    (Op.CMPE, 5, 5, 8, 1),
    (Op.CMPNE, 5, 5, 8, 0),
    (Op.CMPSLT, 0x80, 0, 8, 1),
    (Op.CMPULT, 0x80, 0, 8, 0),
    (Op.CMPSGT, 0x7F, 0x80, 8, 1),
    (Op.CMPUGT, 0x7F, 0x80, 8, 0),
    (Op.CMPSLE, 0xFF, 0xFF, 8, 1),
    (Op.CMPULE, 0xFE, 0xFF, 8, 1),
    (Op.CMPSGE, 0x80, 0x7F, 8, 0),
    (Op.CMPUGE, 0x80, 0x7F, 8, 1),
    (Op.ADD, (1 << 64) - 1, 1, 64, 0),
]


@pytest.mark.parametrize("op, x, y, width, expected", KNOWN, ids=lambda v: getattr(v, "name", str(v)))
def test_known_answers(op, x, y, width, expected):
    assert binop(op, x, y, width) == expected
    assert binary_value(op, x, y, width) == expected


@pytest.mark.parametrize("op, x, y, width", [
    (Op.DIVU, 5, 0, 8), (Op.MODU, 5, 0, 8), (Op.DIVS, 5, 0, 8), (Op.MODS, 5, 0, 8),
    (Op.DIVS, 0x80, 0xFF, 8), (Op.MODS, 0x80, 0xFF, 8), (Op.DIVS, 1 << 63, (1 << 64) - 1, 64),
])
def test_undefined_operations(op, x, y, width):
    with pytest.raises(EvalError):
        binop(op, x, y, width)


@pytest.mark.parametrize("op, value, width, operand_width, expected", [
    (Op.NOT, 0x0F, 8, 8, 0xF0),
    (Op.NEG, 1, 8, 8, 0xFF),
    (Op.NEG, 0x80, 8, 8, 0x80),
    (Op.NEG, 0, 8, 8, 0),
    (Op.SX, 0x80, 32, 8, 0xFFFFFF80),
    (Op.SX, 0x7F, 32, 8, 0x7F),
    (Op.ZX, 0x80, 32, 8, 0x80),
    (Op.LOW_PART, 0x1234, 8, 16, 0x34),
    (Op.SX, 0x1234, 8, 16, 0x34),
    (Op.ZX, 0x1FF, 8, 16, 0xFF),
])
def test_unary_known_answers(op, value, width, operand_width, expected):
    assert unary_value(op, value, width, operand_width) == expected
    node = UnaryOp(op, Const(value, operand_width), width)
    assert evaluate(node, {}, 64) == expected


def test_negative_shift_amounts_shift_everything_out():
    """A width-0 constant can hold a negative amount; read as unsigned it is out of range (no ValueError)."""
    assert binary_value(Op.LSL, 1, -1, 32) == 0
    assert binary_value(Op.LSR, 0x80000000, -1, 32) == 0
    assert binary_value(Op.ASR, 0x80000000, -1, 32) == 0xFFFFFFFF
    assert binary_value(Op.ASR, 0x40000000, -5, 32) == 0


def test_invalid_operations():
    with pytest.raises(EvalError):
        binary_value(Op.NOT, 1, 2, 8)
    with pytest.raises(EvalError):
        unary_value(Op.ADD, 1, 8, 8)


# -- independent reference ---------------------------------------------------------


def _ref(op, x, y, w):
    m = 2 ** w
    sx = x - m if x >= m // 2 else x
    sy = y - m if y >= m // 2 else y
    if op is Op.ADD:
        return (x + y) % m
    if op is Op.SUB:
        return (x - y) % m
    if op is Op.MUL:
        return (x * y) % m
    if op is Op.AND:
        return int("".join("1" if p == q == "1" else "0" for p, q in zip(format(x, f"0{w}b"), format(y, f"0{w}b"))), 2)
    if op is Op.OR:
        return int("".join("1" if "1" in (p, q) else "0" for p, q in zip(format(x, f"0{w}b"), format(y, f"0{w}b"))), 2)
    if op is Op.XOR:
        return int("".join("1" if p != q else "0" for p, q in zip(format(x, f"0{w}b"), format(y, f"0{w}b"))), 2)
    if op in (Op.DIVU, Op.MODU):
        if y == 0:
            return None
        return x // y if op is Op.DIVU else x - (x // y) * y
    if op in (Op.DIVS, Op.MODS):
        if sy == 0 or (sx == -(m // 2) and sy == -1):
            return None
        q = sx // sy
        if q < 0 and q * sy != sx:
            q += 1  # floor -> truncation
        return (q if op is Op.DIVS else sx - q * sy) % m
    bits = format(x, f"0{w}b")
    if op is Op.LSL:
        return (x * 2 ** y) % m if y < w else 0
    if op is Op.LSR:
        return x // 2 ** y if y < w else 0
    if op is Op.ASR:
        filled = (bits[0] * min(y, w) + bits)[:w]
        return int(filled, 2)
    if op is Op.ROL:
        r = y % w
        return int(bits[r:] + bits[:r], 2)
    if op is Op.ROR:
        r = y % w
        return int(bits[w - r:] + bits[:w - r], 2)
    compare = {
        Op.CMPE: x == y, Op.CMPNE: x != y, Op.CMPULT: x < y, Op.CMPULE: x <= y, Op.CMPUGT: x > y, Op.CMPUGE: x >= y,
        Op.CMPSLT: sx < sy, Op.CMPSLE: sx <= sy, Op.CMPSGT: sx > sy, Op.CMPSGE: sx >= sy,
    }
    return int(compare[op])


@pytest.mark.parametrize("width", [1, 3, 8, 16, 32, 64])
def test_against_reference(width):
    rng = random.Random(42 + width)
    ops = [op for op in Op if op not in UNARY_OPS]
    corners = [0, 1, (1 << width) - 1, 1 << (width - 1), (1 << (width - 1)) - 1]
    for _ in range(600):
        op = rng.choice(ops)
        x = rng.choice(corners) if rng.random() < 0.3 else rng.getrandbits(width)
        y = rng.choice(corners) if rng.random() < 0.3 else rng.getrandbits(width)
        if op in (Op.LSL, Op.LSR, Op.ASR, Op.ROL, Op.ROR) and rng.random() < 0.7:
            y = rng.randrange(width + 3)
        expected = _ref(op, x, y, width)
        if expected is None:
            with pytest.raises(EvalError):
                binary_value(op, x, y, width)
        else:
            assert binary_value(op, x, y, width) == expected, (op, x, y, width)
            assert binop(op, x, y, width) == expected


class TestSymbols:
    def test_wildcards_and_variables(self):
        node = parse_pattern("?x + eax")
        assert evaluate(node, {"?x": 5, "eax": 7}, 8) == 12
        assert evaluate(node, {"?x": 0xFF, "eax": 1}, 8) == 0

    def test_missing_symbol(self):
        with pytest.raises(EvalError, match="no value"):
            evaluate(parse_pattern("?x + 1"), {}, 8)

    def test_random_symbols(self):
        rng = random.Random(1)
        value = evaluate(parse_expr("a ^ a"), {}, 32, rng)
        assert value == 0

    def test_symbol_widths(self):
        assert evaluate(Var("a", 8), {"a": 0x1FF}, 32) == 0xFF
        assert evaluate(Const(-1), {}, 8) == 0xFF
        assert evaluate(BinOp(Op.ADD, Var("a", 8), Const(1, 8), 8), {"a": 0xFF}, 64) == 0
        assert evaluate(UnaryOp(Op.SX, WildExpr("x"), 64), {"?x": 0x80}, 8) == 0xFFFFFFFFFFFFFF80
        assert evaluate(UnaryOp(Op.SX, WildExpr("x")), {"?x": 0x80}, 8) == 0x80

    def test_env_validation(self):
        with pytest.raises(ConfigError):
            EvalEnv({"a": "1"})  # type: ignore[dict-item]
        with pytest.raises(ConfigError):
            EvalEnv({"a": True})
        with pytest.raises(ConfigError):
            EvalEnv({1: 2})  # type: ignore[dict-item]

    @pytest.mark.parametrize("width", [0, -1, True, MAX_WIDTH + 1, "8"])
    def test_bad_width(self, width):
        with pytest.raises(ConfigError):
            compile_expr(Var("a"), width)

    def test_bad_expression(self):
        with pytest.raises(ConfigError):
            compile_expr("a", 8)  # type: ignore[arg-type]


class TestUninterpreted:
    def test_loads_are_consistent(self):
        env = EvalEnv({"p": 0x1000}, 32, random.Random(3))
        first = compile_expr(parse_expr("[p].d"), 32)(env)
        assert compile_expr(parse_expr("[p].d"), 32)(env) == first
        assert compile_expr(parse_expr("[p].d ^ [p].d"), 32)(env) == 0
        assert compile_expr(parse_expr("[p].b"), 32)(env) < 256
        env.reset()
        assert env.values == {} and env.memory == {}

    def test_loads_need_an_rng(self):
        with pytest.raises(EvalError):
            evaluate(parse_expr("[p]"), {"p": 1}, 8)

    def test_calls_opaque_phi(self):
        rng = random.Random(5)
        env = EvalEnv({"f": 1, "a": 2}, 16, rng)
        call = compile_expr(Call(Var("f"), [Var("a")]), 16)
        assert call(env) == call(env)
        opaque = compile_expr(Opaque("&v", 0, "t"), 16)
        assert opaque(env) == opaque(env)
        phi = compile_expr(Phi([Var("p#1"), Var("p#2")]), 16)
        env.values.update({"p#1": 10, "p#2": 20})
        env.phi_choice = 0
        assert phi(env) == 10
        env.phi_choice = 3
        assert phi(env) == 20

    def test_store_value(self):
        assert evaluate(Store(Var("p"), Const(5), 4), {"p": 0x10}, 32) == ("store", 0x10, 5, 4)

    def test_effective_width(self):
        assert effective_width(Store(Var("p"), Var("v")), 8) == "store"
        assert effective_width(Load(Var("p"), 2), 64) == 16
        assert effective_width(Load(Var("p")), 64) == 64
        assert effective_width(WildExpr("x"), 32) == 32
        assert effective_width(Var("a", 8), 32) == 8
        assert effective_width(Call(Var("f")), 32) == 32


class TestWideUninterpretedValues:
    """A load, call or opaque value can be read wider than the root width it is checked at."""

    @pytest.mark.parametrize("text, width", [
        ("hi: low.d([?a].q u>> 32) => 0", 32),
        ("h: low.b([?a].w u>> 8) => 0", 8),
        ('o: low.w(opaque("x")::32 u>> 16) => 0', 16),
    ])
    def test_the_high_bits_of_a_wide_read_are_sampled(self, text, width):
        from il_rewrite.core.equivalence import verify_rule
        from il_rewrite.core.ruleset import build_rule_set

        result = verify_rule(text, width, 200)
        assert not result.equivalent and "NOT equivalent" in result.describe()
        rule_set = build_rule_set((), [text])
        assert rule_set.rules == () and len(rule_set.issues) == 1

    def test_drawn_values_cover_every_width(self):
        env = EvalEnv(width=8, rng=random.Random(1))
        assert all(env.load(address, 1) < 1 << 8 for address in range(16))  # a read at the root width
        assert any(env.load(address, 8) >> 8 for address in range(16))  # a 64-bit load gets 64 bits
        assert any(env.call(address, (), 32) >> 8 for address in range(16))
        assert any(env.opaque_value(str(index), "", 16) >> 8 for index in range(16))
        salted = EvalEnv(width=8, salt=7)
        assert salted.load(0, 8) == EvalEnv(width=8, salt=7).load(0, 8)  # still deterministic per salt

    def test_a_wider_read_keeps_the_bits_a_narrower_read_saw(self):
        for env in (EvalEnv(width=8, rng=random.Random(3)), EvalEnv(width=8, salt=3)):
            narrow = env.opaque_value("x", "t")
            assert narrow < 1 << 8
            wide = env.opaque_value("x", "t", 64)
            assert wide & 0xFF == narrow and env.opaque_value("x", "t", 64) == wide
            assert env.opaque_value("x", "t") == wide  # memoised: one value, read at any width
            env.reset()
            assert env.memory == {} and env.drawn == {}
