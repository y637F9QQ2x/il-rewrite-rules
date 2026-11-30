from __future__ import annotations

import pytest

from _gen import canonical
from il_rewrite.core.errors import ConfigError
from il_rewrite.core.expr import COMMUTATIVE_OPS, BinOp, Const, Expr, Op, UnaryOp, Var, iter_nodes
from il_rewrite.core.pattern import WildConst, WildVar, parse_expr, wildcards
from il_rewrite.core.printer import format_expr
from il_rewrite.core.rewriter import RewriteEngine, instantiate
from il_rewrite.core.rule_packs import (
    ALGEBRAIC_IDENTITIES,
    DEFAULT_PACKS,
    MBA_EXTENDED,
    MBA_IDENTITIES,
    OPAQUE_EXTENDED,
    OPAQUE_PREDICATES,
    PACK_DESCRIPTIONS,
    PACK_NAMES,
    PACKS,
    load_packs,
    pack_rules,
)

ALL_RULES = load_packs(PACK_NAMES)


def test_spec_pack_contents():
    assert list(OPAQUE_PREDICATES) == [
        "?x ^ ?x => 0", "?x | ~?x => -1", "?x & ~?x => 0", "?x - ?x => 0", "?x ^ 0 => ?x", "?x | 0 => ?x", "?x & -1 => ?x",
    ]
    assert list(MBA_IDENTITIES) == ["(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", "(?x | ?y) - (?x ^ ?y) => ?x & ?y"]


def test_registry():
    assert PACK_NAMES == ("opaque_predicates", "mba_identities", "algebraic", "mba_extended", "opaque_extended")
    assert DEFAULT_PACKS == ("opaque_predicates", "mba_identities")
    assert set(PACK_DESCRIPTIONS) == set(PACK_NAMES)
    assert [text for _, text in PACKS["algebraic"]] == list(ALGEBRAIC_IDENTITIES)
    assert [text for _, text in PACKS["mba_extended"]] == list(MBA_EXTENDED)
    assert [text for _, text in PACKS["opaque_extended"]] == list(OPAQUE_EXTENDED)
    with pytest.raises(TypeError):
        PACKS["new"] = ()  # type: ignore[index]


def test_rules_parse_with_unique_prefixed_names():
    names = [rule.name for rule in ALL_RULES]
    assert len(names) == len(set(names)) == sum(len(entries) for entries in PACKS.values())
    for pack in PACK_NAMES:
        rules = pack_rules(pack)
        assert isinstance(rules, tuple) and rules
        assert all(rule.name.startswith(pack + ".") for rule in rules)
    assert pack_rules("opaque_predicates")[0].name == "opaque_predicates.xor_self"


def test_every_bundled_rule_terminates_by_shrinking():
    assert all(rule.shrinking for rule in ALL_RULES)


def test_load_packs():
    assert load_packs(["mba_identities", "mba_identities"]) == pack_rules("mba_identities")
    assert load_packs([]) == ()
    for bad in ("nope", 5, None):
        with pytest.raises(ConfigError):
            pack_rules(bad)  # type: ignore[arg-type]


def _bindings(rule, width):
    values = {}
    for index, (name, node) in enumerate(wildcards(rule.pattern).items()):
        if isinstance(node, WildVar):
            values[name] = Var(f"v{index}", width)
        elif isinstance(node, WildConst):
            values[name] = Const(index + 3, width)
        else:
            # A compound sub-expression no bundled rule rewrites (so the engine stops after one step).
            values[name] = BinOp(Op.ROL, Var(f"e{index}", width), Const(index + 1, width), width)
    return values


def _commuted(node: Expr, keep) -> Expr:
    if node in keep or not node.children():
        return node
    children = [_commuted(child, keep) for child in node.children()]
    if isinstance(node, BinOp) and node.op in COMMUTATIVE_OPS:
        children.reverse()
    return node.with_children(children)


@pytest.mark.parametrize("rule", ALL_RULES, ids=lambda rule: rule.name)
@pytest.mark.parametrize("width", [8, 32, 64])
def test_match_and_rewrite_each_bundled_rule(rule, width):
    bindings = _bindings(rule, width)
    instance = instantiate(rule.pattern, bindings, width)
    expected = instantiate(rule.replacement, bindings, width)
    assert rule.match(instance) is not None
    assert rule.apply(instance) == expected
    engine = RewriteEngine([rule])
    assert engine.apply_all(instance) == expected
    commuted = _commuted(instance, set(bindings.values()))
    rewritten = rule.apply(commuted)
    assert rewritten is not None, format_expr(commuted)
    assert canonical(rewritten) == canonical(expected)


@pytest.mark.parametrize("rule", ALL_RULES, ids=lambda rule: rule.name)
def test_bundled_rules_do_not_fire_on_near_misses(rule):
    bindings = _bindings(rule, 32)
    instance = instantiate(rule.pattern, bindings, 32)
    if isinstance(instance, BinOp) and instance.op not in (Op.CMPE, Op.CMPNE):
        swapped = BinOp(Op.SUB if instance.op is not Op.SUB else Op.ADD, instance.left, instance.right, 32)
        assert rule.apply(swapped) is None


def test_deobfuscation_scenario():
    w = 32

    def V(name):
        return Var(name, w)

    def C(value):
        return Const(value, w)

    def B(op, left, right):
        return BinOp(op, left, right, w)

    x, y, k = V("x"), V("y"), V("k")
    added = B(Op.ADD, B(Op.XOR, x, y), B(Op.MUL, C(2), B(Op.AND, x, y)))
    noise = B(Op.XOR, k, k)
    masked = B(Op.AND, B(Op.OR, added, noise), B(Op.OR, k, UnaryOp(Op.NOT, k, w)))
    obfuscated = B(Op.SUB, B(Op.OR, masked, C(0)), B(Op.SUB, y, y))
    engine = RewriteEngine(load_packs(PACK_NAMES), fold_constants=True)
    result = engine.simplify(obfuscated)
    assert result.expr == B(Op.ADD, x, y)
    assert result.reason == "fixpoint"
    assert "mba_identities.add_from_xor_and" in result.rules_applied


def test_default_packs_on_text():
    engine = RewriteEngine(load_packs(DEFAULT_PACKS))
    assert engine.apply_all(parse_expr("((a | b) - (a ^ b)) ^ (c - c)")) == parse_expr("a & b")


class TestTwosComplementIncrements:
    """``-~x`` is ``x + 1`` and ``~-x`` is ``x - 1`` (the finding's requested rules)."""

    def _engine(self):
        return RewriteEngine(ALL_RULES, fold_constants=True)

    @staticmethod
    def _w32(text):
        def fix(node):
            children = [fix(child) for child in node.children()]
            if isinstance(node, Var):
                return Var(node.name, 32)
            if isinstance(node, Const):
                return Const(node.value, 32)
            if isinstance(node, BinOp):
                return BinOp(node.op, children[0], children[1], 32)
            if isinstance(node, UnaryOp):
                return UnaryOp(node.op, children[0], 32)
            return node
        return fix(parse_expr(text))

    def test_rules_are_bundled_and_shrinking(self):
        rules = {rule.name: rule for rule in pack_rules("algebraic")}
        assert rules["algebraic.neg_not"].text.endswith("-~?x => ?x + 1")
        assert rules["algebraic.not_neg"].text.endswith("~-?x => ?x - 1")
        assert rules["algebraic.sub_add_const"].shrinking
        assert rules["algebraic.neg_not"].shrinking and rules["algebraic.not_neg"].shrinking

    @pytest.mark.parametrize("text, expected", [
        ("-~a", "a + 1"),
        ("~-a", "a - 1"),
        ("-~a + b", "a + 1 + b"),
        ("b + -~a", "b + (a + 1)"),
        ("~-a + b", "a - 1 + b"),
        ("-~a - 1", "a"),
        ("~-a + 1", "a"),
        ("-~-~a", "a + 2"),
        ("~-~-a", "a - 2"),
        ("-~a + 5", "a + 6"),
        ("~-(a ^ b)", "(a ^ b) - 1"),
    ])
    def test_simplifications(self, text, expected):
        result = self._engine().simplify(self._w32(text))
        assert format_expr(result.expr) == expected and result.reason == "fixpoint"
        assert not any(isinstance(node, UnaryOp) for node in iter_nodes(result.expr))

    def test_no_unary_operator_is_left_behind(self):
        result = self._engine().simplify(self._w32("-~a + b"))
        assert "~" not in format_expr(result.expr) and "-~" not in format_expr(result.expr)

    def test_inner_increments_are_not_undone_by_not_plus_one(self):
        # ~x + 1 => -x and -~x => x + 1 must not ping-pong: both decrease (nodes, unary operations).
        result = self._engine().simplify(self._w32("~a + 1"))
        assert format_expr(result.expr) == "-a" and result.reason == "fixpoint"
