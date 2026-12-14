"""Adapter: new MLIL operations, opaque identity, statement roots, SSA forwarding, emission fidelity, HLIL."""

from __future__ import annotations

import pytest

import binaryninja as bn
from _mlil import FunctionBuilder, build
from il_rewrite import bn_adapter as adapter
from il_rewrite.core import sugar
from il_rewrite.core.expr import BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.rewriter import RewriteEngine, parse_rule
from il_rewrite.core.rule_packs import DEFAULT_PACKS, PACK_NAMES, load_packs

MLIL = bn.MediumLevelILOperation
HLIL = bn.HighLevelILOperation
ENGINE = RewriteEngine(load_packs(PACK_NAMES), fold_constants=True)
DEFAULT = RewriteEngine(load_packs(DEFAULT_PACKS), fold_constants=True)
LITTLE = bn.CoreArchitecture()
BIG = bn.CoreArchitecture("ppc", bn.Endianness.BigEndian, 4)


def convert(builder, index, **options):
    return adapter.MlilConverter(**options).convert(builder.mlil.get_expr(index))


def view_with(builder, start=0x1000, name="sub_1000", arch=None):
    bv = bn.BinaryView(b"\x00" * 0x100, start=start)
    func = bv.add_function(start, name, builder.mlil, arch=arch)
    return bv, func


def rewrite(builder, engine=ENGINE, **options):
    _, func = view_with(builder)
    context = bn.AnalysisContext(func, builder.mlil)
    rewriter = adapter.rewrite_mlil(context, engine, **options)
    return rewriter, context


class TestNewOperations:
    def test_variable_fields_on_little_endian_architectures(self):
        b = FunctionBuilder()
        rax = bn.Variable("rax", width=8)
        index = b.mlil.var_field(1, rax, 1)
        expected = sugar.field(Var("rax", 64), 1, 8)
        assert convert(b, index, little_endian=True).expr == expected
        assert convert(b, b.mlil.var_field(4, rax, 0), little_endian=True).expr == UnaryOp(Op.LOW_PART, Var("rax", 64), 32)
        for options in ({}, {"little_endian": False}):
            assert isinstance(convert(b, index, **options).expr, Opaque)
        untyped = b.mlil.var_field(1, bn.Variable("q"), 1)
        assert isinstance(convert(b, untyped, little_endian=True).expr, Opaque)
        outside = b.mlil.var_field(4, rax, 6)
        assert isinstance(convert(b, outside, little_endian=True).expr, Opaque)

    def test_fields_make_xor_self_rules_see_through_sub_registers(self):
        b = FunctionBuilder()
        b.start()
        rax = bn.Variable("rax", width=8)
        field = b.mlil.var_field(1, rax, 0)
        b.assign_index("r", b.mlil.xor_expr(1, field, b.mlil.var_field(1, rax, 0)), size=1)
        b.finish()
        _, func = view_with(b, arch=LITTLE)
        analysis = adapter.analyze_function(func, ENGINE)
        assert [(f.before, f.after) for f in analysis.findings] == [("low.b(rax) ^ low.b(rax)", "0")]

    def test_variable_splits(self):
        b = FunctionBuilder()
        edx, eax = bn.Variable("edx", width=4), bn.Variable("eax", width=4)
        split = b.mlil.var_split(8, edx, eax)
        assert convert(b, split).expr == sugar.split(Var("edx", 32), Var("eax", 32), 64)
        odd = b.mlil.var_split(8, bn.Variable("dx", width=2), eax)
        assert isinstance(convert(b, odd).expr, Opaque)
        untyped = b.mlil.var_split(8, bn.Variable("h"), eax)
        assert isinstance(convert(b, untyped).expr, Opaque)

    def test_struct_loads(self):
        b = FunctionBuilder()
        index = b.mlil.expr(MLIL.MLIL_LOAD_STRUCT, b.expr("p", 8), 0x10, size=4)
        assert convert(b, index).expr == Load(BinOp(Op.ADD, Var("p", 64), Const(0x10, 64), 64), 4)
        zero = b.mlil.expr(MLIL.MLIL_LOAD_STRUCT, b.expr("p", 8), 0, size=4)
        assert convert(b, zero).expr == Load(Var("p", 64), 4)
        volatile = convert(b, index, volatile_loads=True)
        assert isinstance(volatile.expr, Opaque) and "@" in volatile.expr.tag

    @pytest.mark.parametrize("operation, left, right, size, function", [
        (MLIL.MLIL_MULU_DP, 4, 4, 8, sugar.mulu_dp),
        (MLIL.MLIL_MULS_DP, 4, 4, 8, sugar.muls_dp),
        (MLIL.MLIL_DIVU_DP, 8, 4, 4, sugar.divu_dp),
        (MLIL.MLIL_DIVS_DP, 8, 4, 4, sugar.divs_dp),
        (MLIL.MLIL_MODU_DP, 8, 4, 4, sugar.modu_dp),
        (MLIL.MLIL_MODS_DP, 8, 4, 4, sugar.mods_dp),
    ])
    def test_double_precision(self, operation, left, right, size, function):
        b = FunctionBuilder()
        index = b.mlil.expr(operation, b.expr("a", left), b.expr("b", right), size=size)
        expected = function(Var("a", left * 8), Var("b", right * 8), size * 8)
        assert convert(b, index).expr == expected
        inconsistent = b.mlil.expr(operation, b.expr("a", left), b.expr("b", right), size=size * 2)
        assert isinstance(convert(b, inconsistent).expr, Opaque)

    def test_carries_bits_and_overflow(self):
        b = FunctionBuilder()
        adc = b.mlil.expr(MLIL.MLIL_ADC, b.expr("a"), b.expr("b"), b.expr("c", 1), size=4)
        assert convert(b, adc).expr == sugar.adc(Var("a", 32), Var("b", 32), Var("c", 8), 32)
        rlc = b.mlil.expr(MLIL.MLIL_RLC, b.expr("a"), b.expr("1", 1), b.expr("c", 1), size=4)
        assert convert(b, rlc).expr == sugar.rlc(Var("a", 32), Const(1, 8), Var("c", 8), 32)
        bad = b.mlil.expr(MLIL.MLIL_SBB, b.expr("a", 2), b.expr("b"), b.expr("c", 1), size=4)
        assert isinstance(convert(b, bad).expr, Opaque)
        bit = b.mlil.expr(MLIL.MLIL_TEST_BIT, b.expr("a"), b.expr("3", 1), size=1)
        assert convert(b, bit).expr == sugar.test_bit(Var("a", 32), Const(3, 8), 32)
        overflow = b.mlil.expr(MLIL.MLIL_ADD_OVERFLOW, b.expr("a"), b.expr("b"), size=1)
        assert convert(b, overflow).expr == sugar.add_overflow(Var("a", 32), Var("b", 32), 32)
        mixed = b.mlil.expr(MLIL.MLIL_ADD_OVERFLOW, b.expr("a"), b.expr("b", 2), size=1)
        assert isinstance(convert(b, mixed).expr, Opaque)
        boolean = b.mlil.expr(MLIL.MLIL_BOOL_TO_INT, b.expr("a == b"), size=4)
        assert convert(b, boolean).expr == UnaryOp(Op.BOOL_TO_INT, BinOp(Op.CMPE, Var("a", 32), Var("b", 32), 32), 32)

    def test_test_bit_needs_a_known_operand_width(self):
        b = FunctionBuilder()
        unknown = b.mlil.expr(MLIL.MLIL_TEST_BIT, b.mlil.var(0, b.variable("a")), b.expr("3", 1), size=1)
        assert isinstance(convert(b, unknown).expr, Opaque)


class TestOpaqueIdentity:
    def test_distinct_variables_with_one_name_stay_distinct_inside_opaque_leaves(self):
        b = FunctionBuilder()
        first, second = bn.Variable("x"), bn.Variable("x")
        index = b.mlil.expr(MLIL.MLIL_XOR, b.mlil.var_field(1, first, 1), b.mlil.var_field(1, second, 1), size=1)
        converter = adapter.MlilConverter()
        node = converter.convert(b.mlil.get_expr(index)).expr
        assert node.left.text == node.right.text == "x:1.b"
        assert node.left != node.right and "#" in node.right.tag
        assert ENGINE.simplify(node).changed is False
        same = b.mlil.expr(MLIL.MLIL_XOR, b.mlil.var_field(1, first, 1), b.mlil.var_field(1, first, 1), size=1)
        assert ENGINE.simplify(converter.convert(b.mlil.get_expr(same)).expr).expr == Const(0, 8)

    def test_identity_survives_odd_operands(self):
        converter = adapter.MlilConverter()

        class Odd:
            operation = MLIL.MLIL_FADD
            size = 4
            expr_index = 7

            @property
            def detailed_operands(self):
                return [("list", [bn.Variable("v"), 3], "list"), ("ssa", bn.SSAVariable(bn.Variable("w"), 2), "ssa")]

            def __str__(self):
                return "odd"

        plain, distinct = converter._identity(Odd())
        assert plain == distinct and "w#2" in plain and "[v,3]" in plain


class TestStatementRoots:
    def test_store_and_call_rules_see_whole_statements(self):
        engine = RewriteEngine([parse_rule("st: [?a].d = ?x ^ ?x => [?a].d = 0"),
                                parse_rule("cl: call(?f, ?x ^ ?x) => call(?f, 0)")])
        assert adapter.statement_kinds(engine) == {Store, Call}
        b = build([("store", "p + 8", "q ^ q"), ("call", "f", "k ^ k")])
        _, func = view_with(b)
        analysis = adapter.analyze_function(func, engine)
        assert [(f.before, f.after, f.rules) for f in analysis.findings] == [
            ("[p + 8].d = q ^ q", "[p + 8].d = 0", ("st",)),
            ("call(f, k ^ k)", "call(f, 0)", ("cl",)),
        ]
        rewriter, context = rewrite(b, engine)
        assert rewriter.rewrites == 2
        assert context.mlil.text() == ["[p + 8].d = 0", "result = f(0)"]

    def test_without_statement_rules_operands_are_roots(self):
        b = build([("store", "p", "q ^ q")])
        assert [str(root) for root in adapter.iter_roots(b.mlil[0])] == ["p", "q ^ q"]
        assert [str(root) for root in adapter.iter_roots(b.mlil[0], frozenset({Store}))] == ["[p].d = q ^ q"]
        assert adapter.statement_kinds(object()) == frozenset()

    def test_call_rewritten_into_a_value(self):
        engine = RewriteEngine([parse_rule("dec: call(0x401000, ?x) => ?x ^ 0x55")])
        b = FunctionBuilder()
        b.start()
        b.mlil.set_current_address(b.address)
        index = b.mlil.call([b.variable("result")], b.mlil.const_pointer(8, 0x401000), [b.expr("k")])
        b._append(index)
        b.finish()
        rewriter, context = rewrite(b, engine)
        assert rewriter.rewrites == 1 and context.mlil.text() == ["result = k ^ 0x55"]
        assert context.mlil[0].size == 4

    def test_call_without_a_single_output_is_left_alone(self):
        engine = RewriteEngine([parse_rule("dec: call(0x401000, ?x) => ?x ^ 0x55")])
        b = FunctionBuilder()
        b.start()
        index = b.mlil.call([], b.mlil.const_pointer(8, 0x401000), [b.expr("k")])
        b._append(index)
        b.finish()
        rewriter, context = rewrite(b, engine)
        assert rewriter.rewrites == 0 and rewriter.skipped == 1 and context.mlil is b.mlil

    def test_phi_rules_run_on_the_ssa_form(self):
        engine = RewriteEngine([parse_rule("same: phi(?a, ?a) => ?a")])
        b = build([("assign", "x", "a")])
        ssa = b.mlil.ssa_form
        x1 = bn.SSAVariable(b.variable("x"), 1)
        ssa.set_current_address(0x1100)
        ssa.append(ssa.var_phi(bn.SSAVariable(b.variable("x"), 2), [x1, x1]))
        _, func = view_with(b)
        analysis = adapter.analyze_function(func, engine)
        assert [(f.address, f.before, f.after) for f in analysis.findings] == [(0x1100, "phi(x, x)", "x")]

    def test_phi_analysis_tolerates_missing_ssa(self):
        engine = RewriteEngine([parse_rule("same: phi(?a, ?a) => ?a")])
        b = build([("assign", "x", "a")])
        b.mlil.fail_on["ssa_form"] = RuntimeError("no ssa")
        _, func = view_with(b)
        assert adapter.analyze_function(func, engine).findings == []


MBA_SPREAD = [("assign", "t", "a & b"), ("assign", "u", "a ^ b"), ("ret", "u + t * 2")]


class TestForwarding:
    def test_mba_spread_over_statements(self):
        b = build(MBA_SPREAD)
        _, func = view_with(b)
        plain = adapter.analyze_function(func, DEFAULT)
        assert plain.findings == []
        analysis = adapter.analyze_function(func, DEFAULT, forward=True)
        assert [(f.address, f.before, f.after, f.forwarded) for f in analysis.findings] == [
            (0x1008, "(a ^ b) + (a & b) * 2", "a + b", True)]
        assert analysis.forwarded == 1

    def test_definitions_are_not_copied_into_uses(self):
        b = build([("assign", "t", "a ^ 0"), ("ret", "t + 1")])
        _, func = view_with(b)
        analysis = adapter.analyze_function(func, DEFAULT, forward=True)
        assert [(f.before, f.after, f.forwarded) for f in analysis.findings] == [("a ^ 0", "a", False)]

    def test_multiple_uses_are_not_forwarded(self):
        b = build([("assign", "t", "a & b"), ("assign", "u", "a ^ b"), ("assign", "v", "t + 1"), ("ret", "u + t * 2")])
        _, func = view_with(b)
        assert adapter.analyze_function(func, DEFAULT, forward=True).findings == []

    def test_loads_are_not_forwarded_across_stores(self):
        across = build([("assign", "t", "[p].d"), ("store", "q", "1"), ("ret", "t ^ [p].d")])
        _, func = view_with(across)
        assert adapter.analyze_function(func, DEFAULT, forward=True).findings == []
        same = build([("assign", "t", "[p].d"), ("ret", "t ^ [p].d")])
        _, func = view_with(same)
        found = adapter.analyze_function(func, DEFAULT, forward=True).findings
        assert [(f.before, f.after) for f in found] == [("[p].d ^ [p].d", "0")]

    def test_reassigned_variables_keep_their_version_in_reports(self):
        b = build([("assign", "t", "a & b"), ("assign", "u", "a ^ b"), ("assign", "a", "5"), ("ret", "u + t * 2")])
        _, func = view_with(b)
        found = adapter.analyze_function(func, DEFAULT, forward=True).findings
        assert [(f.before, f.after) for f in found] == [("(a#0 ^ b) + (a#0 & b) * 2", "a#0 + b")]

    def test_workflow_emits_forwarded_results(self):
        rewriter, context = rewrite(build(MBA_SPREAD), DEFAULT, forward=True)
        assert rewriter.rewrites == 1
        assert context.mlil.text() == ["t = a & b", "u = a ^ b", "return a + b"]
        assert rewriter.log[0][3][-1] == "through temporaries"

    def test_workflow_does_not_read_reassigned_variables(self):
        b = build([("assign", "t", "a & b"), ("assign", "u", "a ^ b"), ("assign", "a", "5"), ("ret", "u + t * 2")])
        rewriter, context = rewrite(b, DEFAULT, forward=True)
        assert rewriter.rewrites == 0 and context.mlil is b.mlil

    def test_forwarding_without_ssa_information(self):
        b = build(MBA_SPREAD)
        b.mlil.fail_on["ssa_form"] = RuntimeError("no ssa")
        _, func = view_with(b)
        assert adapter.analyze_function(func, DEFAULT, forward=True).findings == []
        rewriter, _ = rewrite(b, DEFAULT, forward=True)
        assert rewriter.rewrites == 0

    def test_forwarder_rejects_unusual_definitions(self):
        b = build([("assign", "t", "a + 1"), ("ret", "t")])
        ssa = b.mlil.ssa_form
        forwarder = adapter._Forwarder(ssa, 0)
        t1 = bn.SSAVariable(b.variable("t"), 1)
        assert forwarder.definition(t1) is not None
        assert forwarder.definition(bn.SSAVariable(b.variable("a"), 0)) is None  # no definition
        ssa.fail_on["get_ssa_var_definition"] = RuntimeError("broken")
        assert forwarder.definition(t1) is None

    def test_forwarder_limits(self):
        long = " + ".join(f"v{i}" for i in range(40))
        b = build([("assign", "t", long), ("ret", "t ^ 0")])
        forwarder = adapter._Forwarder(b.mlil.ssa_form, 0)
        assert forwarder.definition(bn.SSAVariable(b.variable("t"), 1)) is None
        u = build([("assign", "t", "[p].d"), ("ret", "t")])
        assert adapter._Forwarder(u.mlil.ssa_form, None).definition(bn.SSAVariable(u.variable("t"), 1)) is None


class TestEmissionFidelity:
    def test_folded_comparison_takes_the_size_of_its_statement(self):
        b = FunctionBuilder()
        b.start()
        comparison = b.mlil.expr(MLIL.MLIL_CMP_E, b.expr("x ^ x"), b.expr("0"), size=4)
        b.assign_index("r", comparison, size=1)
        b.finish()
        rewriter, context = rewrite(b)
        assert rewriter.rewrites == 1
        constant = context.mlil[0].src
        assert constant.operation == MLIL.MLIL_CONST and constant.constant == 1 and constant.size == 1

    def test_folded_condition_is_a_byte(self):
        b = build([("if", "(x ^ x) == 0")])
        rewriter, context = rewrite(b)
        assert context.mlil[0].condition.size == 1

    def test_folded_pointers_stay_pointers(self):
        b = FunctionBuilder()
        b.start()
        b.assign_index("p", b.mlil.add(8, b.mlil.const_pointer(8, 0x401000), b.mlil.const(8, 8)), size=8)
        b.finish()
        rewriter, context = rewrite(b)
        value = context.mlil[0].src
        assert value.operation == MLIL.MLIL_CONST_PTR and value.constant == 0x401008

    def test_values_in_mapped_segments_become_pointers(self):
        b = FunctionBuilder()
        b.start()
        b.assign_index("p", b.mlil.xor_expr(8, b.mlil.const(8, 0x400000), b.mlil.const(8, 0x10)), size=8)
        b.assign_index("q", b.mlil.xor_expr(8, b.mlil.const(8, 0x30), b.mlil.const(8, 0x10)), size=8)
        b.finish()
        bv = bn.BinaryView(b"\x00" * 0x1000, start=0x400000)
        func = bv.add_function(0x400000, "f", b.mlil)
        context = bn.AnalysisContext(func, b.mlil)
        adapter.rewrite_mlil(context, ENGINE)
        assert context.mlil[0].src.operation == MLIL.MLIL_CONST_PTR
        assert context.mlil[1].src.operation == MLIL.MLIL_CONST

    def test_variables_read_by_the_original_can_be_emitted(self):
        engine = RewriteEngine([parse_rule("swap: ?x - ?y => -(?y - ?x)")], max_fires=1)
        rewriter, context = rewrite(build([("assign", "r", "a - b")]), engine)
        assert context.mlil.text() == ["r = -(b - a)"]

    def test_root_size_helper(self):
        cmp = BinOp(Op.CMPE, Var("a", 32), Var("b", 32), 32)
        assert adapter.MlilRewriter._root_size(cmp, Const(1, 32), None, 4) == 4
        assert adapter.MlilRewriter._root_size(Var("a", 32), Const(1, 32), None, 4) == 4

        class Broken:
            @property
            def operation(self):
                raise AttributeError("x")

        assert adapter.MlilRewriter._root_size(cmp, Const(1, 32), Broken(), 4) == 4
        # a value replaced by a comparison: the comparison keeps its operand size, not its consumer's
        assert adapter.MlilRewriter._root_size(BinOp(Op.OR, cmp, Const(0, 8), 8), cmp, None, 1) == 4
        unknown = BinOp(Op.CMPE, Var("a"), Var("b"), 0)
        assert adapter.MlilRewriter._root_size(BinOp(Op.OR, unknown, Const(0, 8), 8), unknown, None, 1) is None
        odd = BinOp(Op.CMPE, Var("a", 12), Var("b", 12), 12)
        assert adapter.MlilRewriter._root_size(BinOp(Op.OR, odd, Const(0, 8), 8), odd, None, 1) is None
        assert adapter.MlilRewriter._root_size(cmp, BinOp(Op.CMPNE, Var("a", 32), Var("b", 32), 32), None, 4) == 4

    def test_comparison_that_replaces_a_value_keeps_its_operand_size(self):
        """``r.b = ((a - a) == b) | 0`` becomes ``r.b = 0 == b`` with a 4-byte comparison of 4-byte operands."""
        for engine in (ENGINE, DEFAULT):
            b = FunctionBuilder()
            b.start()
            comparison = b.mlil.expr(MLIL.MLIL_CMP_E, b.expr("a - a"), b.expr("b"), size=4)
            value = b.mlil.expr(MLIL.MLIL_OR, comparison, b.mlil.const(1, 0), size=1)
            b.assign_index("r", value, size=1)
            b.finish()
            rewriter, context = rewrite(b, engine)
            assert rewriter.rewrites == 1
            statement = context.mlil[0]
            assert statement.operation == MLIL.MLIL_SET_VAR and statement.size == 1
            src = statement.src
            assert src.operation == MLIL.MLIL_CMP_E and src.size == 4
            assert (src.left.size, src.right.size) == (4, 4)

    def test_live_check_and_pointer_helpers(self):
        with pytest.raises(adapter._CannotEmit):
            adapter.MlilRewriter._check_live("not a pair", None)
        with pytest.raises(adapter._CannotEmit):
            adapter.MlilRewriter._check_live((bn.Variable("a"), 0), object())
        rewriter = adapter.MlilRewriter(ENGINE, view=object())
        assert rewriter._address_size == 0
        assert not rewriter._is_pointer(0x401000, 8, adapter._Emission(Const(0), {}, {}, 8, True, False, None, "", (), None))

    def test_store_of_unknown_size_is_not_emitted(self):
        rewriter = adapter.MlilRewriter(ENGINE)
        with pytest.raises(adapter._CannotEmit):
            rewriter._check(Store(Var("p", 64), Const(0)), {}, 0, True)
        assert rewriter._check(Call(Var("f", 64), [Const(1, 32)]), {}, 4, True, {"f": object()}) is None


class TestDisplay:
    def test_versions_are_dropped_when_unambiguous(self):
        assert adapter.display_text(Var("a#1", 32), BinOp(Op.ADD, Var("a#1", 32), Var("b#2", 32), 32)) == ("a", "a + b")
        assert adapter.display_text(BinOp(Op.ADD, Var("a#1", 32), Var("a#2", 32), 32)) == ("a#1 + a#2",)
        assert adapter.display_text(BinOp(Op.ADD, Var("a#1", 32), Var("a", 32), 32)) == ("a#1 + a",)
        assert adapter.display_text(Var("a#1", 32), keep={"a#1"}) == ("a#1",)


def hlil_function(statements):
    """``statements`` builds the HLIL body with the helper ``h``."""
    function = bn.HighLevelILFunction()
    vars_ = {}

    def var(name, size=4):
        vars_.setdefault(name, bn.Variable(name))
        return function.expr(HLIL.HLIL_VAR, vars_[name], size=size)

    body = statements(function, var)
    function.root = function.expr(HLIL.HLIL_BLOCK, body)
    return function


class TestHlil:
    def make(self):
        def statements(f, var):
            f.current_address = 0x2000
            mba = f.expr(HLIL.HLIL_ADD, f.expr(HLIL.HLIL_XOR, var("a"), var("b"), size=4),
                         f.expr(HLIL.HLIL_MUL, f.expr(HLIL.HLIL_CONST, 2, size=4),
                                f.expr(HLIL.HLIL_AND, var("a"), var("b"), size=4), size=4), size=4)
            assign = f.expr(HLIL.HLIL_ASSIGN, var("r"), mba)
            f.current_address = 0x2004
            condition = f.expr(HLIL.HLIL_CMP_E, f.expr(HLIL.HLIL_XOR, var("c"), var("c"), size=4),
                               f.expr(HLIL.HLIL_CONST, 0, size=4), size=4)
            branch = f.expr(HLIL.HLIL_IF, condition, f.expr(HLIL.HLIL_BLOCK, []), f.expr(HLIL.HLIL_BLOCK, []))
            f.current_address = 0x2008
            load = f.expr(HLIL.HLIL_DEREF, f.expr(HLIL.HLIL_ADD, var("p", 8), f.expr(HLIL.HLIL_CONST, 0, size=8), size=8),
                          size=4)
            call = f.expr(HLIL.HLIL_CALL, var("g", 8), [load, f.expr(HLIL.HLIL_UNDEF)])
            ret = f.expr(HLIL.HLIL_RET, [f.expr(HLIL.HLIL_SUB, var("r"), var("r"), size=4), call])
            return [assign, branch, ret]

        return hlil_function(statements)

    def test_findings(self):
        bv = bn.BinaryView(b"\x00" * 0x10, start=0x2000)
        func = bv.add_function(0x2000, "h", hlil=self.make())
        analysis = adapter.analyze_function(func, ENGINE, level="hlil")
        found = [(f.address, f.before, f.after) for f in analysis.findings]
        assert found == [
            (0x2000, "(a ^ b) + 2 * (a & b)", "a + b"),
            (0x2004, "(c ^ c) == 0", "1"),
            (0x2008, "r - r", "0"),
            (0x2008, "call(g, [p + 0].d, undefined)", "call(g, [p].d, undefined)"),
        ]
        assert analysis.errors == 0 and not analysis.no_il

    def test_hlil_specific_operations(self):
        f = bn.HighLevelILFunction()
        converter = adapter.HlilConverter(little_endian=True)
        names = {}

        class Vars:
            def __getattr__(self, name):
                return names.setdefault(name, bn.Variable(name))

        bn_vars = Vars()
        split = f.expr(HLIL.HLIL_SPLIT, f.expr(HLIL.HLIL_VAR, bn_vars.edx, size=4),
                       f.expr(HLIL.HLIL_VAR, bn_vars.eax, size=4), size=8)
        assert converter.convert(f.get_expr(split)).expr == sugar.split(Var("edx", 32), Var("eax", 32), 64)
        bad = f.expr(HLIL.HLIL_SPLIT, f.expr(HLIL.HLIL_VAR, bn_vars.dx, size=2),
                     f.expr(HLIL.HLIL_VAR, bn_vars.eax, size=4), size=8)
        assert isinstance(converter.convert(f.get_expr(bad)).expr, Opaque)
        ssa = f.expr(HLIL.HLIL_VAR_SSA, bn.SSAVariable(bn_vars.v, 2), size=4)
        assert converter.convert(f.get_expr(ssa)).expr == Var("v#2", 32)
        dp = f.expr(HLIL.HLIL_MULU_DP, f.expr(HLIL.HLIL_VAR, bn_vars.a, size=4),
                    f.expr(HLIL.HLIL_VAR, bn_vars.b, size=4), size=8)
        assert converter.convert(f.get_expr(dp)).expr == sugar.mulu_dp(Var("a", 32), Var("b", 32), 64)
        carry = f.expr(HLIL.HLIL_ADC, f.expr(HLIL.HLIL_VAR, bn_vars.a, size=4),
                       f.expr(HLIL.HLIL_VAR, bn_vars.b, size=4), f.expr(HLIL.HLIL_VAR, bn_vars.c, size=1),
                       size=4)
        assert converter.convert(f.get_expr(carry)).expr == sugar.adc(Var("a", 32), Var("b", 32), Var("c", 8), 32)
        bit = f.expr(HLIL.HLIL_TEST_BIT, f.expr(HLIL.HLIL_VAR, bn_vars.a, size=4), f.expr(HLIL.HLIL_CONST, 3, size=1),
                     size=1)
        assert converter.convert(f.get_expr(bit)).expr == sugar.test_bit(Var("a", 32), Const(3, 8), 32)
        overflow = f.expr(HLIL.HLIL_ADD_OVERFLOW, f.expr(HLIL.HLIL_VAR, bn_vars.a, size=4),
                          f.expr(HLIL.HLIL_VAR, bn_vars.b, size=4), size=1)
        assert converter.convert(f.get_expr(overflow)).expr == sugar.add_overflow(Var("a", 32), Var("b", 32), 32)
        field = f.expr(HLIL.HLIL_STRUCT_FIELD, f.expr(HLIL.HLIL_VAR, bn_vars.s, size=8), 8, 0, size=4)
        assert isinstance(converter.convert(f.get_expr(field)).expr, Opaque)
        volatile = adapter.HlilConverter(volatile_loads=True)
        deref = f.expr(HLIL.HLIL_DEREF, f.expr(HLIL.HLIL_VAR, bn_vars.p, size=8), size=4)
        assert "@" in volatile.convert(f.get_expr(deref)).expr.tag
        pointer = f.expr(HLIL.HLIL_VAR, bn_vars.p, size=8)
        for read in (f.expr(HLIL.HLIL_DEREF_FIELD, pointer, 4, 0, size=4),
                     f.expr(HLIL.HLIL_ARRAY_INDEX, pointer, f.expr(HLIL.HLIL_CONST, 2, size=8), size=4),
                     f.expr(HLIL.HLIL_STRUCT_FIELD, pointer, 8, 0, size=4)):
            node = volatile.convert(f.get_expr(read)).expr
            assert isinstance(node, Opaque) and "@" in node.tag
            node = converter.convert(f.get_expr(read)).expr
            assert isinstance(node, Opaque) and "@" not in node.tag
        assert not converter.is_value(object())

    @staticmethod
    def returning(body, engine=DEFAULT, **options):
        """Analyse an HLIL function ``return <body>`` (``body`` builds the expression with ``f`` and ``var``)."""
        def statements(f, var):
            f.current_address = 0x2000
            return [f.expr(HLIL.HLIL_RET, [body(f, var)])]

        bv = bn.BinaryView(b"\x00" * 0x10, start=0x2000)
        func = bv.add_function(0x2000, "h", hlil=hlil_function(statements))
        return adapter.analyze_function(func, engine, level="hlil", **options)

    @pytest.mark.parametrize("operation", [HLIL.HLIL_SUB, HLIL.HLIL_XOR])
    def test_nested_calls_never_compare_equal(self, operation):
        """``rand() - rand()`` is not 0: two calls inside one expression are two evaluations."""
        def body(f, var):
            return f.expr(operation, f.expr(HLIL.HLIL_CALL, var("g", 8), [], size=4),
                          f.expr(HLIL.HLIL_CALL, var("g", 8), [], size=4), size=4)

        for engine in (DEFAULT, ENGINE):
            analysis = self.returning(body, engine)
            assert analysis.findings == [] and analysis.errors == 0

    def test_nested_assignments_never_compare_equal(self):
        def body(f, var):
            first = f.expr(HLIL.HLIL_ASSIGN, var("x"), var("a"), size=4)
            second = f.expr(HLIL.HLIL_ASSIGN, var("x"), var("a"), size=4)
            return f.expr(HLIL.HLIL_SUB, first, second, size=4)

        assert self.returning(body).findings == []

    def test_operands_of_nested_calls_are_still_analysed(self):
        def body(f, var):
            argument = f.expr(HLIL.HLIL_XOR, var("a"), var("a"), size=4)
            return f.expr(HLIL.HLIL_SUB, f.expr(HLIL.HLIL_CALL, var("g", 8), [argument], size=4), var("x"), size=4)

        assert [(item.before, item.after) for item in self.returning(body).findings] == [("a ^ a", "0")]

    def test_root_calls_stay_calls_and_nested_calls_are_unique_leaves(self):
        f = bn.HighLevelILFunction()
        g = bn.Variable("g")
        call = f.expr(HLIL.HLIL_CALL, f.expr(HLIL.HLIL_VAR, g, size=8), [], size=4)
        converter = adapter.HlilConverter()
        assert converter.convert(f.get_expr(call)).expr == Call(Var("g", 64), [])
        outer = f.expr(HLIL.HLIL_ADD, call, f.expr(HLIL.HLIL_CONST, 1, size=4), size=4)
        conversion = converter.convert(f.get_expr(outer))
        nested = conversion.expr.left
        assert isinstance(nested, Opaque) and "@" in nested.tag
        assert [str(item) for item in conversion.deferred] == ["g"]

    @pytest.mark.parametrize("volatile, expected", [(True, []), (False, ["0"])])
    def test_volatile_loads_cover_field_reads(self, volatile, expected):
        """``regs->DR ^ regs->DR`` is a memory-mapped register read twice when loads are volatile."""
        def body(f, var):
            return f.expr(HLIL.HLIL_XOR, f.expr(HLIL.HLIL_DEREF_FIELD, var("p", 8), 4, 0, size=4),
                          f.expr(HLIL.HLIL_DEREF_FIELD, var("p", 8), 4, 0, size=4), size=4)

        analysis = self.returning(body, volatile_loads=volatile)
        assert [item.after for item in analysis.findings] == expected

    def test_no_hlil(self):
        bv = bn.BinaryView(b"\x00" * 0x10)
        for hlil in (None, RuntimeError("no hlil"), bn.HighLevelILFunction()):
            analysis = adapter.analyze_function(bv.add_function(0, "f", hlil=hlil), ENGINE, level="hlil")
            assert analysis.no_il and analysis.findings == []

    def test_the_node_limit_marks_the_analysis_as_truncated(self, monkeypatch):
        bv = bn.BinaryView(b"\x00" * 0x10, start=0x2000)
        func = bv.add_function(0x2000, "h", hlil=self.make())
        assert adapter.analyze_function(func, ENGINE, level="hlil").truncated is False
        monkeypatch.setattr(adapter, "_MAX_HLIL_NODES", 1)
        analysis = adapter.analyze_function(func, ENGINE, level="hlil")
        assert analysis.truncated and not analysis.cancelled  # partial, and the report says so

    def test_cancellation(self):
        bv = bn.BinaryView(b"\x00" * 0x10, start=0x2000)
        func = bv.add_function(0x2000, "h", hlil=self.make())
        analysis = adapter.analyze_function(func, ENGINE, level="hlil", cancelled=lambda: True)
        assert analysis.cancelled and analysis.findings == []

    def test_finding_limit(self):
        bv = bn.BinaryView(b"\x00" * 0x10, start=0x2000)
        func = bv.add_function(0x2000, "h", hlil=self.make())
        analysis = adapter.analyze_function(func, ENGINE, level="hlil", max_findings=1)
        assert analysis.truncated and len(analysis.findings) == 1


class TestAnalysisFlags:
    def test_cancellation_is_recorded(self):
        b = build([("assign", "r", "a ^ a"), ("assign", "s", "b ^ b")])
        _, func = view_with(b)
        analysis = adapter.analyze_function(func, ENGINE, cancelled=lambda: True)
        assert analysis.cancelled and analysis.findings == []

    def test_forwarded_findings_are_labelled_in_comments(self):
        b = build(MBA_SPREAD)
        bv, func = view_with(b)
        findings = adapter.analyze_function(func, DEFAULT, forward=True).findings
        ledger = adapter.load_ledger(bv)
        adapter.annotate_function(func, findings, ledger)
        assert func.comments[0x1008].endswith("(mba_identities.add_from_xor_and, through temporaries)")
