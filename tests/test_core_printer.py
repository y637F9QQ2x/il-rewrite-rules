from __future__ import annotations

import random

import pytest

from _gen import PatternFactory, random_expr
from il_rewrite.core.expr import BinOp, Const, Expr, Load, Op, Opaque, Store, UnaryOp, Var
from il_rewrite.core.pattern import COMPLEMENT_OF, EQ, MASK, NE, parse_expr, parse_pattern
from il_rewrite.core.printer import format_constraint, format_expr, format_name, format_number, format_pattern, format_rule_text
from il_rewrite.core.rewriter import RewriteRule, parse_rule


@pytest.mark.parametrize("text, display", [
    ("(?x ^ ?y) + 2*(?x & ?y)", "(?x ^ ?y) + 2 * (?x & ?y)"),
    ("?x * ?y & 1", "(?x * ?y) & 1"),
    ("?x & ?y | ?z", "(?x & ?y) | ?z"),
    ("?x << ?y + 1", "?x << (?y + 1)"),
    ("(?x == ?y) & 1", "(?x == ?y) & 1"),
    ("(?x & 1) == 0", "(?x & 1) == 0"),
    ("a - (b - c)", "a - (b - c)"),
    ("a - b - c", "a - b - c"),
    ("a + (b + c)", "a + (b + c)"),
    ("a * b + c", "a * b + c"),
    ("-(5)", "-(5)"),
    ("--a", "--a"),
    ("--5", "--5"),
    ("~-5", "~-5"),
    ("~(a + b)", "~(a + b)"),
    ("rol.d(a, 3)", "rol.d(a, 3)"),
    ("[a].d", "[a].d"),
    ("[a]", "[a]"),
    ("load(a, 3)", "load(a, 3)"),
    ("[a].q = b", "[a].q = b"),
    ("store(a, b, 3)", "store(a, b, 3)"),
    ("call(f, 1, a)", "call(f, 1, a)"),
    ("phi(a#1, a#2)", "phi(a#1, a#2)"),
    ('opaque("&v", "tag")', "&v"),
    ("?c:const{ne 0} + ?c", "?c:const{ne 0} + ?c"),
    ("?v:var ^ ?v", "?v:var ^ ?v"),
    ("sx.q(a) s< 0", "sx.q(a) s< 0"),
    ("a u/ b s% c", "a u/ b s% c"),
    ("eax::32 ^ 0xff::8", "eax ^ 0xff"),
])
def test_display(text, display):
    assert format_expr(parse_pattern(text)) == display


@pytest.mark.parametrize("node, lossless", [
    (BinOp(Op.XOR, Var("eax", 32), Var("ebx", 32), 32), "(eax::32 ^ ebx::32)::32"),
    (UnaryOp(Op.NOT, Var("a"), 8), "(~a)::8"),
    (UnaryOp(Op.NEG, Const(5, 32), 32), "(-(5::32))::32"),
    (BinOp(Op.ROL, Var("a"), Const(1), 24), "rol(a, 1)::24"),
    (BinOp(Op.ROL, Var("a"), Const(1), 32), "rol.d(a, 1)"),
    (UnaryOp(Op.SX, Var("a", 8), 64), "sx.q(a::8)"),
    (UnaryOp(Op.ZX, Var("a"), 12), "zx(a)::12"),
    (Opaque("&v", 64, "t"), 'opaque("&v", "t")::64'),
    (Opaque('say "hi" \\'), 'opaque("say \\"hi\\" \\\\")'),
    (Const(-1, 8), "0xff::8"),
    (Const(-16), "-0x10"),
    (Load(Var("p"), 4), "[p].d"),
    (Store(Var("p"), Const(0, 32), 4), "[p].d = 0::32"),
])
def test_lossless(node, lossless):
    assert format_expr(node, widths=True) == lossless
    assert parse_expr(lossless) == node


def test_names_and_numbers():
    assert format_name("eax#3") == "eax#3"
    assert format_name("cond:0") == "`cond:0`"
    assert format_name("a`b") == "`a\\`b`"
    assert format_name("x#") == "`x#`"
    assert [format_number(v) for v in (0, 9, 10, 255, -1, -16)] == ["0", "9", "0xa", "0xff", "-1", "-0x10"]


def test_constraints_and_rules():
    assert [format_constraint(c) for c in (EQ(-1), NE(0), MASK(8), COMPLEMENT_OF("d"))] == [
        "eq -1", "ne 0", "mask 8", "complement ?d"]
    with pytest.raises(TypeError):
        format_constraint(object())  # type: ignore[arg-type]
    pattern = parse_pattern("?c:const{ne 0} * ?x")
    text = format_rule_text("r", pattern, parse_pattern("?x * ?c:const{ne 0}"), (8, 32))
    assert text == "r: ?c:const{ne 0} * ?x => ?x * ?c @ 8, 32"
    assert format_pattern(pattern, declared=["c"]) == "?c * ?x"


def test_unknown_node():
    class Custom(Expr):
        __slots__ = ()

        def __init__(self) -> None:
            self._finish((), ())

    with pytest.raises(TypeError):
        format_expr(Custom())


def test_lossless_round_trip_fuzz():
    rng = random.Random(42)
    for _ in range(2500):
        node = random_expr(rng, rng.randrange(1, 7))
        text = format_expr(node, widths=True)
        parsed = parse_expr(text)
        assert parsed == node, text
        assert format_expr(parsed, widths=True) == text
        format_expr(node)  # display mode never fails


def test_display_round_trip_without_widths():
    rng = random.Random(7)

    def strip(node):
        children = [strip(child) for child in node.children()]
        if isinstance(node, Var):
            return Var(node.name)
        if isinstance(node, Const):
            return Const(node.value)
        if isinstance(node, BinOp):
            return BinOp(node.op, *children)
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, children[0])
        if isinstance(node, Opaque):
            return None
        return node.with_children(children) if children else node

    checked = 0
    for _ in range(2000):
        node = random_expr(rng, rng.randrange(1, 6))
        if any(isinstance(part, Opaque) for part in node.walk()):
            continue
        plain = strip(node)
        assert parse_expr(format_expr(plain)) == plain
        checked += 1
    assert checked > 1000


def test_pattern_round_trip_fuzz():
    rng = random.Random(42)
    for _ in range(2000):
        factory = PatternFactory(rng)
        pattern = factory.pattern(rng.randrange(1, 5))
        text = format_pattern(pattern)
        assert parse_pattern(text) == pattern, text


def test_rule_round_trip_fuzz():
    rng = random.Random(42)
    built = 0
    for _ in range(2000):
        factory = PatternFactory(rng)
        pattern = factory.pattern(rng.randrange(2, 5))
        if not any(True for _ in pattern.children()) or pattern in factory.wild.values():
            continue
        names = sorted(factory.wild)
        replacement = factory.wild[names[0]] if names and rng.random() < 0.5 else Const(rng.randrange(-3, 300))
        widths = None if rng.random() < 0.7 else sorted({rng.choice((8, 16, 32, 64)) for _ in range(2)})
        try:
            rule = RewriteRule(pattern, replacement, f"r{built}", widths)
        except Exception:  # noqa: BLE001 - e.g. a store pattern with a value replacement
            continue
        assert parse_rule(rule.text) == rule, rule.text
        built += 1
    assert built > 1000


def test_a_variable_named_w_round_trips_through_rule_text():
    from il_rewrite.core.ruleset import format_rules, parse_rules

    rule = parse_rule("u: ?x ^ `W` => `W` ^ ?x")
    assert rule.text == "u: ?x ^ `W` => `W` ^ ?x"
    reloaded = parse_rules(format_rules([rule]))
    assert reloaded.issues == () and [entry.rule for entry in reloaded.entries] == [rule]
    only_in_replacement = parse_rule("v: ?x - ?x => `W`")
    again = parse_rules(format_rules([only_in_replacement]))
    assert [entry.rule for entry in again.entries] == [only_in_replacement]  # not the width reference W
    assert format_expr(Var("W", 32)) == "W"  # display text is unchanged
    assert parse_expr(format_expr(Var("W", 32), widths=True)) == Var("W", 32)
