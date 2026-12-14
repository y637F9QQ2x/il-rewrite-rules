from __future__ import annotations

import pytest

from il_rewrite.core.errors import ExprError, ParseError, PatternError
from il_rewrite.core.expr import BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.pattern import (
    COMPLEMENT_OF,
    EQ,
    MASK,
    NE,
    WildConst,
    Wildcard,
    WildExpr,
    WildVar,
    is_concrete,
    is_valid_rule_name,
    parse_expr,
    parse_pattern,
    parse_rule_parts,
    validate_pattern,
    wildcard_counts,
    wildcards,
)

X, Y, A = WildExpr("x"), WildExpr("y"), WildExpr("a")
a, b, c, d = Var("a"), Var("b"), Var("c"), Var("d")


def B(op, left, right, width=0):
    return BinOp(op, left, right, width)


class TestSpecExamples:
    def test_xor_xor(self):
        assert parse_pattern("?x ^ (?y ^ ?x)") == B(Op.XOR, X, B(Op.XOR, Y, X))

    def test_or_not(self):
        assert parse_pattern("?a | ~?a") == B(Op.OR, A, UnaryOp(Op.NOT, A))

    def test_mba(self):
        expected = B(Op.ADD, B(Op.XOR, X, Y), B(Op.MUL, Const(2), B(Op.AND, X, Y)))
        assert parse_pattern("(?x ^ ?y) + 2*(?x & ?y)") == expected


class TestGrammar:
    @pytest.mark.parametrize("text, expected", [
        ("a + b * c", B(Op.ADD, a, B(Op.MUL, b, c))),
        ("a - b - c", B(Op.SUB, B(Op.SUB, a, b), c)),
        ("a - (b - c)", B(Op.SUB, a, B(Op.SUB, b, c))),
        ("a & b == c", B(Op.AND, a, B(Op.CMPE, b, c))),
        ("a | b ^ c & d", B(Op.OR, a, B(Op.XOR, b, B(Op.AND, c, d)))),
        ("a << b + c", B(Op.LSL, a, B(Op.ADD, b, c))),
        ("a s< b == c u< d", B(Op.CMPE, B(Op.CMPSLT, a, b), B(Op.CMPULT, c, d))),
        ("a s<= b != c u>= d", B(Op.CMPNE, B(Op.CMPSLE, a, b), B(Op.CMPUGE, c, d))),
        ("a s> b", B(Op.CMPSGT, a, b)),
        ("a u> b", B(Op.CMPUGT, a, b)),
        ("a s>= b", B(Op.CMPSGE, a, b)),
        ("a u<= b", B(Op.CMPULE, a, b)),
        ("a u>> 1 s>> 2", B(Op.ASR, B(Op.LSR, a, Const(1)), Const(2))),
        ("a u/ b s% c", B(Op.MODS, B(Op.DIVU, a, b), c)),
        ("a s/ b u% c", B(Op.MODU, B(Op.DIVS, a, b), c)),
        ("~a + -b", B(Op.ADD, UnaryOp(Op.NOT, a), UnaryOp(Op.NEG, b))),
        ("-5 * a", B(Op.MUL, Const(-5), a)),
        ("- 5", Const(-5)),
        ("-(5)", UnaryOp(Op.NEG, Const(5))),
        ("--a", UnaryOp(Op.NEG, UnaryOp(Op.NEG, a))),
        ("--5", UnaryOp(Op.NEG, Const(-5))),
        ("~-5", UnaryOp(Op.NOT, Const(-5))),
        ("a - -1", B(Op.SUB, a, Const(-1))),
        ("rol(a, 3)", B(Op.ROL, a, Const(3))),
        ("ror.d(a, b)", B(Op.ROR, a, b, 32)),
        ("sx.q(a)", UnaryOp(Op.SX, a, 64)),
        ("zx(a)", UnaryOp(Op.ZX, a)),
        ("low.b(a)", UnaryOp(Op.LOW_PART, a, 8)),
        ("[a + 8].d", Load(B(Op.ADD, a, Const(8)), 4)),
        ("[a]", Load(a)),
        ("[a].o", Load(a, 16)),
        ("load(a, 3)", Load(a, 3)),
        ("load.w(a)", Load(a, 2)),
        ("[a].q = b", Store(a, b, 8)),
        ("store(a, b)", Store(a, b)),
        ("store(a, b, 2)", Store(a, b, 2)),
        ("store.t(a, b)", Store(a, b, 10)),
        ("call(f, a, 1)", Call(Var("f"), [a, Const(1)])),
        ("call(f)", Call(Var("f"))),
        ("phi(a#1, a#2)", Phi([Var("a#1"), Var("a#2")])),
        ('opaque("&var_10")', Opaque("&var_10")),
        ('opaque("x", "tag")::32', Opaque("x", 32, "tag")),
        ("eax::32 + 5::8", B(Op.ADD, Var("eax", 32), Const(5, 8))),
        ("`cond:0` == 1", B(Op.CMPE, Var("cond:0"), Const(1))),
        ("-1::8", Const(0xFF, 8)),
        ("0xff::8", Const(0xFF, 8)),
        ("(-5)::8", Const(0xFB, 8)),
        ("(a + b)::16", B(Op.ADD, a, b, 16)),
        ("(~a)::8", UnaryOp(Op.NOT, a, 8)),
        ("~a::8", UnaryOp(Op.NOT, Var("a", 8))),
        ("rol(a, 1)::24", B(Op.ROL, a, Const(1), 24)),
        ("low", Var("low")),
        ("load + 1", B(Op.ADD, Var("load"), Const(1))),
        ("((a))", a),
        ("a # trailing comment", a),
    ])
    def test_parse(self, text, expected):
        assert parse_pattern(text) == expected
        assert parse_expr(text) == expected

    def test_wildcard_kinds(self):
        node = parse_pattern("?x:var + ?c:const + ?e:expr + ?f")
        found = wildcards(node)
        assert [type(found[name]) for name in "xcef"] == [WildVar, WildConst, WildExpr, WildExpr]

    def test_constraints(self):
        node = parse_pattern("?c:const{mask 8, ne 0}")
        assert node == WildConst("c", [NE(0), MASK(8)])
        assert node.constraints == (NE(0), MASK(8))
        assert parse_pattern("?c:const{== -1}") == WildConst("c", [EQ(-1)])
        assert parse_pattern("?c:const{!= 0, eq 0x10}") == WildConst("c", [EQ(16), NE(0)])
        other = parse_pattern("?c:const{~?d} + ?d:const")
        assert wildcards(other)["c"] == WildConst("c", [COMPLEMENT_OF("d")])

    def test_declarations_unify_across_occurrences(self):
        first = parse_pattern("?c:const{ne 0} + ?c")
        assert first.left == first.right == WildConst("c", [NE(0)])
        later = parse_pattern("?c + ?c:const{ne 0}")
        assert later.left == later.right == WildConst("c", [NE(0)])
        merged = parse_pattern("?c:const{ne 0} ^ ?c:const{mask 4}")
        assert merged.left == WildConst("c", [NE(0), MASK(4)])
        assert parse_pattern("?x:var ^ ?x").right == WildVar("x")

    def test_complement_pattern(self):
        node = parse_pattern("(?x & ?a:const) | (?x & ?b:const{complement ?a})")
        assert wildcards(node)["b"].constraints == (COMPLEMENT_OF("a"),)

    @pytest.mark.parametrize("text", [
        "?x:var + ?x:const", "?x:float", "?x:", "?x: 5", "?x:var{ne 0}", "?c:const{complement ?d}",
        "?c:const{complement ?x} + ?x", "?c:const{complement ?c}", "?c:const{eq}", "?c:const{bogus 1}",
        "?c:const{mask}", "?c:const{ne 0", "?c:const{complement 5}", "?c:const{eq x}", "?c:const{}",
        "?c:const{" + ", ".join(f"ne {i}" for i in range(17)) + "}",
        "?x::8 + ?x::16", "[a]::32", "(a::8)::16", "300::8", "-129::8", "a::0", "a::2000", "a::x",
        "a +", "(a", ")", "a b", "=> a", "a => b", "a = b", "([a] = b)", "store(a, b) + 1", "[a] = [b] = c",
        "rol(a)", "sx(a, b)", "load(a, b)", "load(a, 0)", "load.d(a, 4)", "load(a, 200)", "store(a)",
        "phi()", "phi(1, 2)", "opaque()", "opaque(5)", 'opaque("a", "b", "c")', '"text"', 'opaque("")',
        "[a].z", "[a].", "sx.z(a)", "call()", "f(a)", "", "   ", "# nothing", "a,b",
        "(" * 200 + "a" + ")" * 200, "~" * 300 + "a", "a" + " + a" * 1500,
    ])
    def test_invalid(self, text):
        with pytest.raises(ParseError):
            parse_pattern(text)

    def test_concrete_expressions_reject_wildcards(self):
        with pytest.raises(ParseError, match="wildcards are not allowed"):
            parse_expr("a + ?x")

    def test_too_many_pattern_nodes(self):
        text = "a"
        for _ in range(8):
            text = f"({text} + {text})"
        with pytest.raises(ParseError):
            parse_pattern(text)
        assert parse_expr(text).node_count == 511

    def test_error_location(self):
        with pytest.raises(ParseError) as info:
            parse_pattern("?x +\n  ?y +")
        assert info.value.line == 2 and info.value.column == 7


class TestRuleParts:
    def test_full_rule(self):
        parts = parse_rule_parts("mba.add: (?x ^ ?y) + 2*(?x & ?y) => ?x + ?y @ 32, 8, 32")
        assert parts.name == "mba.add"
        assert parts.replacement == B(Op.ADD, X, Y)
        assert parts.widths == (8, 32)

    def test_unnamed(self):
        parts = parse_rule_parts("?x ^ ?x => 0")
        assert parts.name is None and parts.widths is None and parts.replacement == Const(0)

    def test_replacement_shares_declarations(self):
        parts = parse_rule_parts("?c:const{ne 0} * ?x => ?x * ?c")
        assert parts.replacement.right == WildConst("c", [NE(0)])

    def test_name_that_looks_like_a_variable(self):
        assert parse_rule_parts("eax: eax ^ eax => 0").pattern == B(Op.XOR, Var("eax"), Var("eax"))
        assert parse_rule_parts("eax::32 ^ 0 => eax::32").name is None

    @pytest.mark.parametrize("text, message", [
        ("x", "expected '=>'"), ("x =>", "missing replacement"), ("=> x", "unexpected"), ("", "empty rule"),
        ("# c", "empty rule"), ("?x => ?y", "not bound"), ("?x + 1 => ?x:var", "belong in the pattern"),
        ("?c:const + 1 => ?c:const{ne 0}", "belong in the pattern"), ("a => b @ 0", "between 1"),
        ("a => b @ 2000", "between 1"), ("a => b @", "expected a width"), ("a => b @ x", "expected a width"),
        ("a => b @ 8 extra", "unexpected"), ("a => b => c", "unexpected"), ("1abc: a => b", "invalid digit"),
        ("a. : x => y", "found '.'"),
    ])
    def test_invalid_rules(self, text, message):
        with pytest.raises(ParseError) as info:
            parse_rule_parts(text)
        assert message in str(info.value)

    def test_name_too_long(self):
        name = ".".join(["n" * 60] * 3)
        with pytest.raises(ParseError, match="invalid rule name"):
            parse_rule_parts(f"{name}: a => b")


class TestValidation:
    def test_inconsistent_kinds(self):
        with pytest.raises(PatternError):
            validate_pattern(B(Op.ADD, WildVar("x"), WildExpr("x")))
        with pytest.raises(PatternError):
            validate_pattern(B(Op.ADD, WildConst("x", [NE(0)]), WildConst("x")))

    def test_dangling_complement(self):
        with pytest.raises(PatternError):
            validate_pattern(WildConst("c", [COMPLEMENT_OF("d")]))
        with pytest.raises(PatternError):
            validate_pattern(B(Op.ADD, WildConst("c", [COMPLEMENT_OF("d")]), WildExpr("d")))
        assert validate_pattern(B(Op.ADD, WildConst("c", [COMPLEMENT_OF("d")]), WildConst("d")))

    def test_other_errors(self):
        with pytest.raises(PatternError):
            validate_pattern("?x")
        level = [Var("v")] * 256
        while len(level) > 1:
            level = [B(Op.ADD, level[i], level[i + 1]) for i in range(0, len(level), 2)]
        with pytest.raises(PatternError):
            validate_pattern(level[0])

    def test_helpers(self):
        node = parse_pattern("?x + ?y * ?x")
        assert list(wildcards(node)) == ["x", "y"]
        assert wildcard_counts(node) == {"x": 2, "y": 1}
        assert not is_concrete(node)
        assert is_concrete(parse_expr("a + 1"))


class TestConstraints:
    def test_eq_ne(self):
        assert EQ(-1).check(Const(0xFF, 8), {}) is True
        assert EQ(-1).check(Const(-1), {}) is True
        assert EQ(-1).check(Const(0xFF), {}) is False
        assert NE(0).check(Const(0, 32), {}) is False
        assert NE(0).check(Const(1 << 32, 32), {}) is False
        assert NE(0).check(Const(5), {}) is True

    def test_mask(self):
        assert MASK(8).check(Const(0xFF, 16), {}) is True
        assert MASK(8).check(Const(0x100, 16), {}) is False
        assert MASK(0).check(Const(0), {}) is True
        assert MASK(0).check(Const(1), {}) is False
        assert MASK(8).check(Const(-1), {}) is False

    def test_complement(self):
        rule = COMPLEMENT_OF("d")
        assert rule.check(Const(0x0F, 8), {}) is None
        assert rule.check(Const(0x0F, 8), {"d": Var("x")}) is False
        assert rule.check(Const(0x0F, 8), {"d": Const(0xF0, 8)}) is True
        assert rule.check(Const(0x0F, 8), {"d": Const(0xF1, 8)}) is False
        assert rule.check(Const(-6), {"d": Const(5)}) is True
        assert rule.check(Const(0xFFFFFFFA, 32), {"d": Const(5)}) is True
        assert rule.references() == ("d",)
        assert COMPLEMENT_OF("?d") == rule

    def test_value_semantics(self):
        assert EQ(1) == EQ(1) and EQ(1) != EQ(2) and EQ(1) != NE(1)
        assert EQ(1).__eq__(NE(1)) is NotImplemented
        assert EQ(1).__ne__(NE(1)) is NotImplemented
        assert len({EQ(1), EQ(1), NE(1)}) == 2
        assert repr(MASK(8)) == "MASK(8)" and repr(COMPLEMENT_OF("d")) == "COMPLEMENT_OF('d')"
        assert EQ(3).references() == ()
        with pytest.raises(AttributeError):
            EQ(1).value = 2  # type: ignore[misc]

    @pytest.mark.parametrize("factory, value", [
        (EQ, "1"), (EQ, True), (NE, 1.5), (EQ, 1 << 1024), (MASK, -1), (MASK, 2000), (MASK, "8"),
        (COMPLEMENT_OF, ""), (COMPLEMENT_OF, "1x"), (COMPLEMENT_OF, 5), (COMPLEMENT_OF, "a-b"),
    ])
    def test_invalid(self, factory, value):
        with pytest.raises(PatternError):
            factory(value)


class TestWildcards:
    def test_abstract(self):
        with pytest.raises(TypeError):
            Wildcard("x")

    @pytest.mark.parametrize("name", ["", "1x", "a-b", "x" * 65, 5, None])
    def test_bad_names(self, name):
        with pytest.raises(ExprError):
            WildExpr(name)

    def test_const_wildcard_validation(self):
        with pytest.raises(ExprError):
            WildConst("c", 5)  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            WildConst("c", "ne 0")  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            WildConst("c", [1])  # type: ignore[list-item]
        with pytest.raises(ExprError):
            WildConst("c", [NE(i) for i in range(17)])
        with pytest.raises(ExprError):
            WildConst("c", [COMPLEMENT_OF("c")])

    def test_canonical_constraints(self):
        assert WildConst("c", [MASK(8), NE(0), NE(0)]).constraints == (NE(0), MASK(8))
        assert WildConst("c", [MASK(8), NE(0)]) == WildConst("c", [NE(0), MASK(8)])
        assert repr(WildConst("c", [NE(0)])) == "WildConst('c', [NE(0)])"
        assert repr(WildConst("c")) == "WildConst('c')"

    def test_accepts(self):
        assert WildExpr("x").accepts(Load(a))
        assert WildVar("x").accepts(a) and not WildVar("x").accepts(Const(1))
        assert WildConst("x").accepts(Const(1)) and not WildConst("x").accepts(a)
        assert WildVar("x") != WildExpr("x")
        assert repr(WildVar("v")) == "WildVar('v')"


@pytest.mark.parametrize("name, valid", [
    ("a", True), ("mba.add_or", True), ("_x.y_2", True), ("", False), ("1a", False), ("a..b", False),
    ("a b", False), ("a.", False), (".a", False), ("a-b", False), (5, False), ("x" * 129, False),
])
def test_rule_names(name, valid):
    assert is_valid_rule_name(name) is valid


class TestRuleWidthLimit:
    """Each width after '@' is verified on its own, so a rule may list at most MAX_RULE_WIDTHS of them."""

    def test_sixteen_widths_parse_and_seventeen_do_not(self):
        from il_rewrite.core.limits import MAX_RULE_WIDTHS

        assert MAX_RULE_WIDTHS == 16
        sixteen = ", ".join(str(width) for width in range(9, 25))
        assert parse_rule_parts(f"r: ?x ^ ?x => 0 @ {sixteen}").widths == tuple(range(9, 25))
        with pytest.raises(ParseError, match="at most 16 widths") as info:
            parse_rule_parts(f"r: ?x ^ ?x => 0 @ {sixteen}, 25")
        assert info.value.column is not None

    def test_repeated_widths_do_not_count(self):
        repeated = ", ".join(["8", "16"] * 200)
        assert parse_rule_parts(f"r: ?x ^ ?x => 0 @ {repeated}").widths == (8, 16)

    def test_the_hostile_width_list_is_rejected_early(self):
        """The audit's trigger: every width from 9 to 1024 (about 5000 characters) after one rule."""
        every = ", ".join(str(width) for width in range(9, 1025))
        with pytest.raises(ParseError, match="at most 16 widths"):
            parse_rule_parts(f"r: ?a:const + ?y => ?y + ?a where (?a & 1) == 2 @ {every}")

    def test_rules_built_in_code_have_the_same_limit(self):
        from il_rewrite.core.errors import RuleError
        from il_rewrite.core.rewriter import RewriteRule

        pattern, replacement = parse_pattern("?x ^ ?x"), parse_pattern("0")
        assert RewriteRule(pattern, replacement, "r", widths=range(1, 17)).widths == tuple(range(1, 17))
        assert RewriteRule(pattern, replacement, "r", widths=[8] * 100).widths == (8,)
        with pytest.raises(RuleError, match="at most 16 widths"):
            RewriteRule(pattern, replacement, "r", widths=range(1, 18))
