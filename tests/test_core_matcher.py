from __future__ import annotations

import itertools
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from _gen import PatternFactory, canonical, random_expr
from il_rewrite.core.errors import ConfigError, ExprError, PatternError
from il_rewrite.core.expr import COMMUTATIVE_OPS, BINARY_OPS, BinOp, Call, Const, Expr, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.matcher import Matcher, iter_matches, match, matches
from il_rewrite.core.pattern import COMPLEMENT_OF, EQ, MASK, NE, WildConst, WildExpr, WildVar, parse_expr, parse_pattern
from il_rewrite.core.printer import format_expr
from il_rewrite.core.rewriter import instantiate

a, b, c = Var("a"), Var("b"), Var("c")


def P(text):
    return parse_pattern(text)


def E(text):
    return parse_expr(text)


class TestBasics:
    def test_bindings(self):
        assert match(P("?x ^ ?y"), E("a ^ (b + 1)")) == {"x": a, "y": E("b + 1")}

    def test_spec_commutativity(self):
        assert match(E("a ^ b"), E("b ^ a")) == {}
        assert match(P("?x ^ b"), E("b ^ a")) == {"x": a}

    @pytest.mark.parametrize("op", sorted(COMMUTATIVE_OPS, key=lambda o: o.value))
    def test_commutative_ops_swap(self, op):
        assert match(BinOp(op, a, b), BinOp(op, b, a)) == {}
        assert match(BinOp(op, a, b), BinOp(op, b, a), commutative=False) is None

    @pytest.mark.parametrize("op", sorted(BINARY_OPS - COMMUTATIVE_OPS, key=lambda o: o.value))
    def test_other_ops_do_not_swap(self, op):
        assert match(BinOp(op, a, b), BinOp(op, a, b)) == {}
        assert match(BinOp(op, a, b), BinOp(op, b, a)) is None

    def test_every_commuted_form_of_the_mba_identity(self):
        pattern = P("(?x ^ ?y) + 2*(?x & ?y)")
        x, y = Var("p"), BinOp(Op.ADD, Var("q"), Const(1))

        def variants(node):
            if node is x or node is y or not isinstance(node, BinOp):
                yield node  # bound sub-trees stay as they are
                return
            for left in variants(node.left):
                for right in variants(node.right):
                    yield BinOp(node.op, left, right)
                    if node.op in COMMUTATIVE_OPS:
                        yield BinOp(node.op, right, left)

        base = BinOp(Op.ADD, BinOp(Op.XOR, x, y), BinOp(Op.MUL, Const(2), BinOp(Op.AND, x, y)))
        forms = set(variants(base))
        assert len(forms) == 16
        for form in forms:
            found = match(pattern, form)
            assert found in ({"x": x, "y": y}, {"x": y, "y": x}), format_expr(form)

    def test_repeated_wildcards_need_equal_subtrees(self):
        assert match(P("?x ^ ?x"), E("a ^ b")) is None
        assert match(P("?x ^ ?x"), E("(a + 1) ^ (a + 1)")) == {"x": E("a + 1")}
        assert match(P("?x ^ ?x"), E("(a + 1) ^ (1 + a)")) is None  # equality is structural

    def test_type_mismatch(self):
        assert match(E("a"), Const(1)) is None
        assert match(E("a + b"), E("a - b")) is None
        assert match(E("a"), E("b")) is None


class TestKinds:
    def test_var_and_const_wildcards(self):
        assert match(P("?v:var + 1"), E("a + 1")) == {"v": a}
        assert match(P("?v:var + 1"), E("2 + 1")) is None
        assert match(P("?v:var + ?c:const"), E("2 + 1")) is None
        assert match(P("?c:const ^ ?x"), E("a ^ 5")) == {"c": Const(5), "x": a}
        assert match(P("?c:const ^ ?x"), E("a ^ b")) is None

    @pytest.mark.parametrize("pattern, expr, expected", [
        ("?x + ?c:const{eq 5}", "a + 5", True),
        ("?x + ?c:const{eq 5}", "a + 6", False),
        ("?x + ?c:const{ne 0}", "a + 0", False),
        ("?x + ?c:const{ne 0}", "a + 3", True),
        ("?x + ?c:const{mask 8}", "a + 0xff", True),
        ("?x + ?c:const{mask 8}", "a + 0x100", False),
        ("?x + ?c:const{mask 8, ne 0}", "a + 0", False),
    ])
    def test_constraints(self, pattern, expr, expected):
        assert (match(P(pattern), E(expr)) is not None) is expected

    def test_complement_is_checked_once_both_are_bound(self):
        pattern = P("(?x & ?c2:const{complement ?c1}) | (?x & ?c1:const)")
        assert match(pattern, E("(a & 0xf0::8) | (a & 0x0f::8)")) is not None
        assert match(pattern, E("(a & 0x0f::8) | (a & 0xf0::8)")) is not None
        assert match(pattern, E("(a & 0xf0::8) | (a & 0x1f::8)")) is None
        assert match(pattern, E("(a & -6) | (a & 5)")) is not None


class TestWidths:
    def test_polymorphic_constants(self):
        pattern = P("?x & -1")
        assert match(pattern, BinOp(Op.AND, Var("a", 8), Const(0xFF, 8), 8)) is not None
        assert match(pattern, BinOp(Op.AND, Var("a", 32), Const(0xFFFFFFFF, 32), 32)) is not None
        assert match(pattern, E("a & -1")) is not None
        assert match(pattern, BinOp(Op.AND, Var("a", 16), Const(0xFF, 16), 16)) is None
        assert match(pattern, E("a & 0xff")) is None

    def test_explicit_widths(self):
        assert match(E("a & 0xff::8"), BinOp(Op.AND, a, Const(0xFF, 8))) is not None
        assert match(E("a & 0xff::8"), BinOp(Op.AND, a, Const(0xFF, 16))) is None
        assert match(E("eax::32"), Var("eax")) is None
        assert match(E("eax"), Var("eax", 32)) is not None
        assert match(P("(?x + ?y)::32"), BinOp(Op.ADD, a, b, 16)) is None
        assert match(P("(~?x)::32"), UnaryOp(Op.NOT, a, 16)) is None

    def test_uniform_operand_width(self):
        mixed = BinOp(Op.XOR, Var("a", 8), Var("a", 8), 32)
        assert match(P("?x ^ ?x"), mixed) is None
        same = BinOp(Op.XOR, Var("a", 32), Var("a", 32), 32)
        assert match(P("?x ^ ?x"), same) == {"x": Var("a", 32)}
        assert match(P("~?x"), UnaryOp(Op.NOT, Var("a", 8), 32)) is None
        unknown = BinOp(Op.XOR, Var("a"), Var("a"), 32)
        assert match(P("?x ^ ?x"), unknown) is not None

    def test_free_operand_positions(self):
        shift = BinOp(Op.LSL, Var("a", 32), Const(1, 8), 32)
        assert match(P("?x << ?n"), shift) == {"x": Var("a", 32), "n": Const(1, 8)}
        extend = UnaryOp(Op.ZX, Var("a", 8), 32)
        assert match(P("zx(?x)"), extend) == {"x": Var("a", 8)}
        load = Load(Var("p", 64), 4)
        assert match(P("[?p].d"), load) == {"p": Var("p", 64)}


class TestOtherNodes:
    def test_loads(self):
        assert match(P("[?a]"), Load(a, 4)) == {"a": a}
        assert match(P("[?a].d"), Load(a, 4)) == {"a": a}
        assert match(P("[?a].q"), Load(a, 4)) is None

    def test_stores(self):
        assert match(P("[?a].d = ?v"), Store(a, b, 4)) == {"a": a, "v": b}
        assert match(P("[?a] = ?v"), Store(a, b, 8)) is not None
        assert match(P("[?a].w = ?v"), Store(a, b, 4)) is None

    def test_calls_and_phis(self):
        assert match(P("call(?f, ?x)"), Call(a, [b])) == {"f": a, "x": b}
        assert match(P("call(?f, ?x)"), Call(a, [b, c])) is None
        assert match(P("phi(?p, ?p)"), Phi([Var("x#1"), Var("x#1")])) == {"p": Var("x#1")}
        assert match(P("phi(?p, ?p)"), Phi([Var("x#1"), Var("x#2")])) is None
        assert match(P("phi(?p)"), Phi([Var("x#1"), Var("x#2")])) is None

    def test_opaque(self):
        node = Opaque("&v", 64, "t")
        assert match(Opaque("&v", 0, "t"), node) == {}
        assert match(Opaque("&v", 64, "t"), node) == {}
        assert match(Opaque("&v", 32, "t"), node) is None
        assert match(Opaque("&v", 0, "u"), node) is None
        assert match(P("?x ^ ?x"), BinOp(Op.XOR, node, node)) == {"x": node}


class TestApi:
    def test_iter_matches(self):
        assert list(iter_matches(P("?x + ?y"), E("a + b"))) == [{"x": a, "y": b}, {"x": b, "y": a}]
        assert list(iter_matches(P("?x + ?y"), E("a + a"))) == [{"x": a, "y": a}]
        assert matches(P("?x + ?y"), E("a + b")) and not matches(P("?x - ?x"), E("a - b"))

    def test_results_are_independent_copies(self):
        matcher = Matcher(P("?x + ?y"))
        first = matcher.match(E("a + b"))
        first["x"] = c
        assert matcher.match(E("a + b")) == {"x": a, "y": b}

    def test_budget(self):
        pattern = P("((?a + ?b) + (?c + ?d)) + ((?e + ?f) + (?g + ?h))")
        expr = E("((p + q) + (r + s)) + ((t + v) + (w + z))")
        assert Matcher(pattern).match(expr) is not None
        result = Matcher(pattern, max_steps=5).search(expr)
        assert result.bindings is None and result.exhausted and result.steps == 6
        assert Matcher(pattern).search(expr, max_steps=5).exhausted
        assert list(iter_matches(pattern, expr, max_steps=5)) == []
        assert match(P("?x ^ ?x"), E("a ^ b"), max_steps=1) is None

    @pytest.mark.parametrize("steps", [0, -1, True, "5", 1.5])
    def test_bad_budget(self, steps):
        with pytest.raises(ConfigError):
            Matcher(P("?x"), max_steps=steps)

    def test_errors(self):
        with pytest.raises(PatternError):
            match("?x", a)  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            match(P("?x"), "a")  # type: ignore[arg-type]
        with pytest.raises(PatternError):
            match(BinOp(Op.ADD, WildVar("x"), WildExpr("x")), E("a + a"))

    def test_shared_matcher_is_thread_safe(self):
        matcher = Matcher(P("(?x ^ ?y) + 2*(?x & ?y)"))
        exprs = [E(f"(v{i} ^ w{i}) + 2 * (w{i} & v{i})") for i in range(200)]
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(matcher.match, exprs * 4))
        assert all(result is not None for result in results)
        assert results[:200] == results[200:400]


_canonical = canonical


def _concrete_leaf(rng):
    return random.choice([Var("a"), Var("b"), Const(rng.randrange(5)), BinOp(Op.ADD, Var("c"), Const(1))])


class TestFuzz:
    """Width-free trees, so a match is purely structural (modulo commutativity)."""

    def test_matches_are_sound(self):
        rng = random.Random(42)
        found = 0
        for _ in range(2500):
            pattern = PatternFactory(rng, constraints=True, widths=False).pattern(rng.randrange(1, 4))
            expr = random_expr(rng, rng.randrange(1, 5), widths=False)
            bindings = match(pattern, expr)
            if bindings is None:
                continue
            found += 1
            assert _canonical(instantiate(pattern, bindings)) == _canonical(expr)
        assert found > 50

    def test_matches_are_complete(self):
        rng = random.Random(42)
        for _ in range(2500):
            factory = PatternFactory(rng, constraints=False, widths=False)
            pattern = factory.pattern(rng.randrange(1, 4))
            bindings = {}
            for name, node in factory.wild.items():
                if isinstance(node, WildVar):
                    bindings[name] = Var(f"v_{name}")
                elif isinstance(node, WildConst):
                    bindings[name] = Const(rng.randrange(-5, 5))
                else:
                    bindings[name] = rng.choice([Var(f"e_{name}"), BinOp(Op.MUL, Var("m"), Const(rng.randrange(9)))])
            expr = instantiate(pattern, bindings)
            found = match(pattern, expr)
            assert found is not None, format_expr(pattern)
            assert _canonical(instantiate(pattern, found)) == _canonical(expr)
            for permutation in itertools.islice(iter_matches(pattern, expr), 4):
                assert _canonical(instantiate(pattern, permutation)) == _canonical(expr)
