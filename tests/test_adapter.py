from __future__ import annotations

import json

import pytest

import binaryninja as bn
from _mlil import FunctionBuilder, build
from il_rewrite import bn_adapter as adapter
from il_rewrite.core.annotate import LEDGER_FORMAT, LEGACY_METADATA_KEY, METADATA_KEY, TAG, Ledger
from il_rewrite.core.expr import META_OPS, BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.limits import MAX_DEPTH
from il_rewrite.core.pattern import parse_expr
from il_rewrite.core.report import Finding
from il_rewrite.core.rewriter import RewriteEngine, parse_rule
from il_rewrite.core.rule_packs import PACK_NAMES, load_packs

MLIL = bn.MediumLevelILOperation
ENGINE = RewriteEngine(load_packs(PACK_NAMES), fold_constants=True)


def convert(builder, index, **options):
    return adapter.MlilConverter(**options).convert(builder.mlil.get_expr(index))


def view_with(builder, start=0x1000, name="sub_1000"):
    bv = bn.BinaryView(b"\x00" * 0x100, start=start)
    func = bv.add_function(start, name, builder.mlil)
    return bv, func


class TestConversion:
    def test_variables_and_constants(self):
        b = FunctionBuilder()
        assert convert(b, b.expr("eax")).expr == Var("eax", 32)
        assert convert(b, b.expr("5", size=1)).expr == Const(5, 8)
        assert convert(b, b.mlil.const(4, -1)).expr == Const(0xFFFFFFFF, 32)
        assert convert(b, b.mlil.const_pointer(8, 0x401000)).expr == Const(0x401000, 64)
        assert convert(b, b.mlil.const(0, -3)).expr == Const(-3)
        ssa = b.mlil.var_ssa(4, bn.SSAVariable(b.variable("eax"), 3))
        assert convert(b, ssa).expr == Var("eax#3", 32)

    @pytest.mark.parametrize("text, op", [
        ("a + b", Op.ADD), ("a - b", Op.SUB), ("a * b", Op.MUL), ("a u/ b", Op.DIVU), ("a s/ b", Op.DIVS),
        ("a u% b", Op.MODU), ("a s% b", Op.MODS), ("a & b", Op.AND), ("a | b", Op.OR), ("a ^ b", Op.XOR),
        ("a << b", Op.LSL), ("a u>> b", Op.LSR), ("a s>> b", Op.ASR), ("rol(a, b)", Op.ROL), ("ror(a, b)", Op.ROR),
        ("a == b", Op.CMPE), ("a != b", Op.CMPNE), ("a s< b", Op.CMPSLT), ("a u< b", Op.CMPULT),
        ("a s<= b", Op.CMPSLE), ("a u<= b", Op.CMPULE), ("a s> b", Op.CMPSGT), ("a u> b", Op.CMPUGT),
        ("a s>= b", Op.CMPSGE), ("a u>= b", Op.CMPUGE),
    ])
    def test_binary_operations(self, text, op):
        b = FunctionBuilder()
        node = convert(b, b.expr(text)).expr
        assert node == BinOp(op, Var("a", 32), Var("b", 32), 32)

    def test_comparison_width_comes_from_the_operands(self):
        b = FunctionBuilder()
        index = b.mlil.expr(MLIL.MLIL_CMP_E, b.expr("a"), b.expr("b"), size=1)
        assert convert(b, index).expr.width == 32

    def test_unary_operations(self):
        b = FunctionBuilder()
        assert convert(b, b.expr("~a")).expr == UnaryOp(Op.NOT, Var("a", 32), 32)
        assert convert(b, b.expr("-a")).expr == UnaryOp(Op.NEG, Var("a", 32), 32)
        sx = b.mlil.expr(MLIL.MLIL_SX, b.expr("a", size=1), size=8)
        assert convert(b, sx).expr == UnaryOp(Op.SX, Var("a", 8), 64)
        assert convert(b, b.mlil.expr(MLIL.MLIL_ZX, b.expr("a"), size=8)).expr.op is Op.ZX
        assert convert(b, b.mlil.expr(MLIL.MLIL_LOW_PART, b.expr("a"), size=1)).expr.op is Op.LOW_PART

    def test_memory_calls_phis(self):
        b = FunctionBuilder()
        assert convert(b, b.expr("[p + 8].d")).expr == Load(BinOp(Op.ADD, Var("p", 64), Const(8, 64), 64), 4)
        store = b.mlil.store(2, b.expr("p", 8), b.expr("v", 2))
        assert convert(b, store).expr == Store(Var("p", 64), Var("v", 16), 2)
        call = b.mlil.call([b.variable("r")], b.expr("f", 8), [b.expr("x")])
        assert convert(b, call).expr == Call(Var("f", 64), [Var("x", 32)])
        phi = b.mlil.var_phi(bn.SSAVariable(b.variable("x"), 3),
                             [bn.SSAVariable(b.variable("x"), 1), bn.SSAVariable(b.variable("x"), 2)])
        assert convert(b, phi).expr == Phi([Var("x#1"), Var("x#2")])

    def test_volatile_loads(self):
        b = FunctionBuilder()
        index = b.expr("[p ^ p].d")
        conversion = convert(b, index, volatile_loads=True)
        assert isinstance(conversion.expr, Opaque) and "@" in conversion.expr.tag
        assert [str(item) for item in conversion.deferred] == ["p ^ p"]
        again = convert(b, index, volatile_loads=True)
        assert again.expr == conversion.expr  # same expression index, same tag

    def test_opaque_operations(self):
        b = FunctionBuilder()
        address = convert(b, b.mlil.address_of(b.variable("buf")))
        assert address.expr == Opaque("&buf", 0, "MLIL_ADDRESS_OF")
        assert address.deferred == [] and address.covered == [b.mlil.get_expr_count() - 1]
        undefined_a = convert(b, b.mlil.undefined()).expr
        undefined_b = convert(b, b.mlil.undefined()).expr
        assert undefined_a != undefined_b and undefined_a.tag.startswith("MLIL_UNDEF@")
        fadd = b.mlil.expr(MLIL.MLIL_FADD, b.expr("x ^ x"), b.expr("y"), size=4)
        conversion = convert(b, fadd)
        assert isinstance(conversion.expr, Opaque) and len(conversion.deferred) == 2
        assert conversion.expr.text == "(x ^ x) f+ y"

    def test_same_variable_names_are_disambiguated(self):
        b = FunctionBuilder()
        first, second = bn.Variable("x"), bn.Variable("x")
        index = b.mlil.expr(MLIL.MLIL_XOR, b.mlil.var(4, first), b.mlil.var(4, second), size=4)
        node = convert(b, index).expr
        assert node == BinOp(Op.XOR, Var("x", 32), Var("x~2", 32), 32)
        assert ENGINE.simplify(node).changed is False
        converter = adapter.MlilConverter()
        assert converter.var_name(first) == "x" and converter.var_name(second) == "x~2" and converter.var_name(first) == "x"

    def test_weird_names(self):
        converter = adapter.MlilConverter()

        class Nameless:
            name = ""
            identifier = 77

            def __str__(self):
                return ""

        assert converter.var_name(bn.Variable("a\nb")) == "a b"
        assert converter.var_name(Nameless()) == "var"
        with pytest.raises(ValueError):
            converter.ssa_name(bn.SSAVariable(bn.Variable("q"), -1))

    def test_api_failures_degrade_to_opaque(self):
        b = FunctionBuilder()
        index = b.expr("a + 1")
        instr = b.mlil.get_expr(index)

        class Broken:
            operation = MLIL.MLIL_CONST
            size = 4
            expr_index = 999
            address = 0

            @property
            def constant(self):
                raise AttributeError("no constant")

            @property
            def detailed_operands(self):
                raise TypeError("no operands")

            def __str__(self):
                raise RuntimeError("cannot render")

        conversion = adapter.MlilConverter().convert(Broken())
        assert isinstance(conversion.expr, Opaque) and conversion.expr.text == "?"
        assert conversion.expr.tag == "MLIL_CONST@999"
        assert conversion.deferred == [] and conversion.covered == []
        assert adapter.sub_expressions(Broken()) == []
        assert adapter.MlilConverter().convert(instr).expr == BinOp(Op.ADD, Var("a", 32), Const(1, 32), 32)

    def test_odd_sizes(self):
        class Odd:
            operation = MLIL.MLIL_VAR
            size = True
            expr_index = "x"
            src = bn.Variable("v")
            detailed_operands = []

        node = adapter.MlilConverter().convert(Odd()).expr
        assert node == Var("v")

    def test_deep_expressions_are_split(self):
        b = FunctionBuilder()
        index = b.expr("x ^ x")
        for _ in range(MAX_DEPTH + 40):
            index = b.mlil.not_expr(4, index)
        conversion = convert(b, index)
        assert conversion.expr.depth == MAX_DEPTH
        assert len(conversion.deferred) == 1
        b.assign_index("r", index)
        b.finish()
        _, func = view_with(b)
        analysis = adapter.analyze_function(func, ENGINE)
        assert analysis.errors == 0 and analysis.expressions == 2
        # the upper part collapses NOT pairs around the opaque cut; the lower part is fully simplified
        assert [finding.rules[0] for finding in analysis.findings] == ["algebraic.not_not", "opaque_predicates.xor_self"]
        assert analysis.findings[1].after == "0xffffffff"

    def test_huge_expressions_are_split(self):
        b = FunctionBuilder()
        leaves = [b.expr(f"v{i}") for i in range(4096)]
        while len(leaves) > 1:
            leaves = [b.mlil.add(4, leaves[i], leaves[i + 1]) for i in range(0, len(leaves), 2)]
        conversion = convert(b, leaves[0])
        assert isinstance(conversion.expr, Opaque) and len(conversion.deferred) == 2


class TestAnalysis:
    def test_findings(self):
        b = build([
            ("assign", "r", "(a ^ b) + 2 * (a & b)"),
            ("assign", "s", "c + 1"),
            ("store", "p + 8", "q ^ q"),
            ("if", "((c * (c + 1)) & 1) == 0"),
            ("ret", "r - r"),
            ("call", "f", "k ^ 0", "[p].d"),
        ])
        _, func = view_with(b)
        analysis = adapter.analyze_function(func, ENGINE)
        assert analysis.expressions == 9 and analysis.errors == 0 and not analysis.truncated
        found = [(f.address, f.before, f.after) for f in analysis.findings]
        assert found == [
            (0x1000, "(a ^ b) + 2 * (a & b)", "a + b"),
            (0x1008, "q ^ q", "0"),
            (0x100C, "((c * (c + 1)) & 1) == 0", "1"),
            (0x1010, "r - r", "0"),
            (0x1014, "k ^ 0", "k"),
        ]
        first = analysis.findings[0]
        assert first.function == "sub_1000" and first.function_start == 0x1000
        assert first.rules == ("mba_identities.add_from_xor_and",)
        assert (first.nodes_before, first.nodes_after) == (9, 3)

    def test_limits_and_cancellation(self):
        b = build([("assign", f"r{i}", f"v{i} ^ v{i}") for i in range(10)])
        _, func = view_with(b)
        limited = adapter.analyze_function(func, ENGINE, max_findings=3)
        assert len(limited.findings) == 3 and limited.truncated
        calls = []

        def cancelled():
            calls.append(1)
            return len(calls) > 2

        partial = adapter.analyze_function(func, ENGINE, cancelled=cancelled)
        assert len(partial.findings) == 2

    def test_unavailable_il(self):
        bv = bn.BinaryView(b"\x00" * 16)
        # A function without IL is reported as such, not as an unreadable expression.
        for analysis in (
            adapter.analyze_function(bv.add_function(0, "none", None), ENGINE),
            adapter.analyze_function(bv.add_function(4, "raises", RuntimeError("no il")), ENGINE),
        ):
            assert analysis.no_il and analysis.errors == 0 and analysis.expressions == 0
        broken = bn.MediumLevelILFunction()
        broken.fail_on["basic_blocks"] = RuntimeError("blocks")
        analysis = adapter.analyze_function(bv.add_function(8, "blocks", broken), ENGINE)
        assert analysis.no_il and analysis.errors == 0

    def test_cancel_interrupts_a_simplification_in_progress(self, monkeypatch):
        monkeypatch.setattr(adapter, "_CANCEL_POLL_SECONDS", 0.0)  # poll at every match attempt
        b = build([("assign", "r", "(a ^ b) + 2 * (a & b)"), ("assign", "s", "c ^ c")])
        _, func = view_with(b)
        flag = {"cancel": False, "polls": 0}

        def cancelled():
            flag["polls"] += 1
            return flag["cancel"]

        class Cancelling(RewriteEngine):
            def simplify(self, expr, max_iterations=100, should_stop=None):
                assert should_stop is not None
                flag["cancel"] = True  # Cancel is pressed while the first expression is being simplified
                return super().simplify(expr, max_iterations, should_stop=should_stop)

        analysis = adapter.analyze_function(func, Cancelling(load_packs(PACK_NAMES)), cancelled=cancelled)
        assert analysis.cancelled and analysis.expressions == 1 and analysis.findings == []
        assert adapter.analyze_function(func, ENGINE, cancelled=lambda: False).findings  # not cancelled: findings

    def test_engine_errors_are_counted(self):
        b = build([("assign", "r", "a ^ a")])
        _, func = view_with(b)

        class Failing:
            def simplify(self, expr, max_iterations=100):
                from il_rewrite.core.errors import ExprError
                raise ExprError("boom")

        assert adapter.analyze_function(func, Failing()).errors == 1  # type: ignore[arg-type]

    def test_helpers(self):
        class Odd:
            name = 5
            start = True

        assert adapter.function_name(Odd()) == "<unnamed>" and adapter.function_start(Odd()) == 0
        assert adapter.function_name(object()) == "<unnamed>" and adapter.function_start(object()) == 0
        b = build([("assign", "r", "a + 1")])
        assert [str(root) for root in adapter.iter_roots(b.mlil[0])] == ["a + 1"]


class TestAnnotations:
    def test_annotate_and_clear(self):
        b = build([("assign", "r", "a ^ a"), ("assign", "s", "b - b")])
        bv, func = view_with(b)
        func.set_comment_at(0x1000, "keep me")
        findings = adapter.analyze_function(func, ENGINE).findings
        ledger = adapter.load_ledger(bv)
        assert adapter.annotate_function(func, findings, ledger) == 2
        adapter.save_ledger(bv, ledger)
        assert func.comments[0x1000] == "keep me\n[il-rewrite] a ^ a => 0 (opaque_predicates.xor_self)"
        assert func.comments[0x1004].startswith(TAG)
        assert bv.metadata[METADATA_KEY]["sites"] == [[0x1000, 0x1000], [0x1000, 0x1004]]
        assert adapter.clear_annotations(bv) == 2
        assert func.comments == {0x1000: "keep me"} and METADATA_KEY not in bv.metadata

    def test_stale_annotations_are_replaced(self):
        b = build([("assign", "r", "a ^ a"), ("assign", "s", "b - b")])
        bv, func = view_with(b)
        ledger = Ledger()
        findings = adapter.analyze_function(func, ENGINE).findings
        adapter.annotate_function(func, findings, ledger)
        adapter.annotate_function(func, findings[:1], ledger)
        assert list(func.comments) == [0x1000] and ledger.sites() == [(0x1000, 0x1000)]
        adapter.annotate_function(func, [], ledger)
        assert func.comments == {} and len(ledger) == 0

    def test_malformed_ledger_is_ignored(self):
        bv = bn.BinaryView(b"")
        bv.store_metadata(METADATA_KEY, {"format": "junk"})
        assert len(adapter.load_ledger(bv)) == 0
        assert any("malformed" in line for level, line, _ in bn.LOG if level == "warn")

        class Exploding(bn.BinaryView):
            def query_metadata(self, key):
                raise RuntimeError("database closed")

            def remove_metadata(self, key):
                raise KeyError(key)

        exploding = Exploding(b"")
        assert len(adapter.load_ledger(exploding)) == 0
        adapter.save_ledger(exploding, Ledger())
        assert adapter.clear_annotations(exploding) == 0

    def test_clear_with_missing_functions_and_plain_comments(self):
        b = build([("assign", "r", "a + 1")])
        bv, func = view_with(b)
        func.set_comment_at(0x1000, "user only")
        bv.store_metadata(METADATA_KEY, Ledger({0x1000: [0x1000], 0x5000: [0x5004]}).to_metadata())
        assert adapter.clear_annotations(bv) == 0
        assert func.comments == {0x1000: "user only"}

    NEWER = {"format": LEDGER_FORMAT, "version": 2, "sites": [[0, 4]]}
    """A ledger as a later release of the plugin might write it."""

    def test_a_ledger_from_a_newer_version_is_never_overwritten(self):
        b = build([("assign", "r", "a ^ a")])
        bv, _ = view_with(b)
        bv.store_metadata(METADATA_KEY, self.NEWER)
        ledger = adapter.load_ledger(bv)
        assert ledger.read_only and len(ledger) == 0
        assert any("newer version of IL Rewrite Rules" in text for level, text, _ in bn.LOG if level == "warn")
        ledger.add(0x1000, 0x1000)
        adapter.save_ledger(bv, ledger)
        assert bv.metadata[METADATA_KEY] == self.NEWER
        assert adapter.clear_annotations(bv) == 0
        assert bv.metadata[METADATA_KEY] == self.NEWER

    def test_find_and_remove_leave_a_newer_ledger_and_its_comments_alone(self, plugin_env):
        b = build([("assign", "r", "a ^ a")])
        bv, func = view_with(b)
        comment = f"{TAG} written by a newer version"
        func.set_comment_at(0x1000, comment)
        bv.store_metadata(METADATA_KEY, self.NEWER)
        stored = json.dumps(bv.metadata[METADATA_KEY], sort_keys=True)
        task = plugin_env.cmd_find_function(bv, func)
        assert len(task.findings) == 1 and task.annotated == 0 and bv.transactions == 0
        assert json.dumps(bv.metadata[METADATA_KEY], sort_keys=True) == stored
        assert func.comments == {0x1000: comment}
        assert "comments not written: the annotation ledger was written by a newer version" in bv.reports[-1][2]
        assert plugin_env.cmd_clear_annotations(bv).result == 0
        assert json.dumps(bv.metadata[METADATA_KEY], sort_keys=True) == stored
        assert func.comments == {0x1000: comment}

    def test_cancelled_clear_keeps_the_sites_it_did_not_reach(self):
        bv = bn.BinaryView(b"\x00" * 0x400, start=0x1000)
        functions = []
        for start in (0x1000, 0x1100, 0x1200):
            func = bv.add_function(start, f"sub_{start:x}", build([("assign", "r", "a ^ a")], address=start).mlil)
            func.set_comment_at(start, f"{TAG} x")
            functions.append(func)
        bv.store_metadata(METADATA_KEY, Ledger({0x1000: [0x1000], 0x1100: [0x1100], 0x1200: [0x1200]}).to_metadata())
        polls = []
        progress = []

        def cancelled():
            polls.append(True)
            return len(polls) > 1

        assert adapter.clear_annotations(bv, cancelled, lambda done, total: progress.append((done, total))) == 1
        assert progress == [(1, 3)] and len(polls) == 2
        assert bv.metadata[METADATA_KEY]["sites"] == [[0x1100, 0x1100], [0x1200, 0x1200]]
        assert functions[0].comments == {} and all(func.comments for func in functions[1:])
        assert adapter.clear_annotations(bv) == 2 and METADATA_KEY not in bv.metadata

    def test_the_ledger_key_follows_the_package_name(self):
        assert METADATA_KEY == "il_rewrite.state" and LEGACY_METADATA_KEY == "il_rewrite.annotations"

    def test_a_ledger_saved_by_an_earlier_release_is_read_and_moved(self):
        b = build([("assign", "r", "a ^ a"), ("assign", "s", "b - b")])
        bv, func = view_with(b)
        func.set_comment_at(0x1004, f"{TAG} old")
        bv.store_metadata(LEGACY_METADATA_KEY, Ledger({0x1000: [0x1004]}).to_metadata())
        ledger = adapter.load_ledger(bv)
        assert ledger.sites() == [(0x1000, 0x1004)] and not ledger.read_only
        adapter.save_ledger(bv, ledger)
        assert bv.metadata[METADATA_KEY]["sites"] == [[0x1000, 0x1004]]
        assert LEGACY_METADATA_KEY not in bv.metadata
        assert adapter.clear_annotations(bv) == 1 and func.comments == {}
        assert METADATA_KEY not in bv.metadata and LEGACY_METADATA_KEY not in bv.metadata

    def test_both_ledgers_are_merged_so_no_comment_is_orphaned(self):
        bv = bn.BinaryView(b"\x00" * 0x400, start=0x1000)
        functions = []
        for start in (0x1000, 0x1100):
            func = bv.add_function(start, f"sub_{start:x}", build([("assign", "r", "a ^ a")], address=start).mlil)
            func.set_comment_at(start, f"mine\n{TAG} x")
            functions.append(func)
        bv.store_metadata(METADATA_KEY, Ledger({0x1000: [0x1000]}).to_metadata())
        bv.store_metadata(LEGACY_METADATA_KEY, Ledger({0x1000: [0x1000], 0x1100: [0x1100]}).to_metadata())
        assert adapter.load_ledger(bv).sites() == [(0x1000, 0x1000), (0x1100, 0x1100)]
        assert adapter.clear_annotations(bv) == 2
        assert [func.comments for func in functions] == [{0x1000: "mine"}, {0x1100: "mine"}]
        assert METADATA_KEY not in bv.metadata and LEGACY_METADATA_KEY not in bv.metadata

    def test_find_moves_an_old_ledger_to_the_new_key(self, plugin_env):
        b = build([("assign", "r", "a ^ a")])
        bv, func = view_with(b)
        bv.store_metadata(LEGACY_METADATA_KEY, Ledger({0x1000: [0x1000]}).to_metadata())
        task = plugin_env.cmd_find_function(bv, func)
        assert task.annotated == 1
        assert bv.metadata[METADATA_KEY]["sites"] == [[0x1000, 0x1000]] and LEGACY_METADATA_KEY not in bv.metadata

    def test_a_corrupt_old_ledger_is_tolerated_and_dropped_on_save(self):
        bv = bn.BinaryView(b"")
        bv.store_metadata(LEGACY_METADATA_KEY, "not a ledger")
        bv.store_metadata(METADATA_KEY, Ledger({0x1000: [0x1000]}).to_metadata())
        ledger = adapter.load_ledger(bv)
        assert ledger.sites() == [(0x1000, 0x1000)]
        assert any("malformed" in line for level, line, _ in bn.LOG if level == "warn")
        adapter.save_ledger(bv, ledger)
        assert bv.metadata[METADATA_KEY]["sites"] == [[0x1000, 0x1000]] and LEGACY_METADATA_KEY not in bv.metadata

    def test_a_newer_ledger_under_either_key_leaves_both_alone(self):
        bv = bn.BinaryView(b"")
        old = Ledger({0x1000: [0x1000]}).to_metadata()
        bv.store_metadata(METADATA_KEY, self.NEWER)
        bv.store_metadata(LEGACY_METADATA_KEY, old)
        ledger = adapter.load_ledger(bv)
        assert ledger.read_only and len(ledger) == 0
        adapter.save_ledger(bv, ledger)
        assert adapter.clear_annotations(bv) == 0
        assert bv.metadata == {METADATA_KEY: self.NEWER, LEGACY_METADATA_KEY: old}

    def test_a_failed_write_keeps_the_old_ledger(self):
        class ReadOnlyDatabase(bn.BinaryView):
            def store_metadata(self, key, md, flags=None, isAuto=None):
                raise RuntimeError("database is read-only")

        bv = ReadOnlyDatabase(b"")
        old = Ledger({0x1000: [0x1000]}).to_metadata()
        bv.metadata[LEGACY_METADATA_KEY] = old
        with pytest.raises(RuntimeError):
            adapter.save_ledger(bv, adapter.load_ledger(bv))
        assert bv.metadata == {LEGACY_METADATA_KEY: old}

    def test_findings_from_other_functions_group_by_address(self):
        b = build([("assign", "r", "a + 1")])
        bv, func = view_with(b)
        ledger = Ledger()
        items = [Finding("f", 0x1000, 0x1000, "x", "y", ()), Finding("f", 0x1000, 0x1000, "p", "q", ("r",))]
        assert adapter.annotate_function(func, items, ledger) == 1
        assert func.comments[0x1000] == "[il-rewrite] x => y\n[il-rewrite] p => q (r)"


class TestRewriting:
    def test_rewrite_whole_function(self):
        b = build([
            ("assign", "r", "(a ^ b) + 2 * (a & b)"),
            ("assign", "s", "(x | ~x) & y"),
            ("store", "p + 8", "q ^ q"),
            ("if", "((c * (c + 1)) & 1) == 0"),
            ("ret", "r - r"),
            ("call", "f", "k ^ 0", "[p].d"),
        ])
        bv, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        rewriter = adapter.rewrite_mlil(context, ENGINE)
        assert rewriter.rewrites == 6 and rewriter.skipped == 0
        new = context.mlil
        assert new is not b.mlil and context.mlil_assignments == [new]
        assert new.finalized and new.ssa_generated and new.copied_from is b.mlil
        assert new.text() == ["r = a + b", "s = y", "[p + 8].d = 0", "if (1) then 1 else 2", "return 0", "result = f(k, [p].d)"]
        assert rewriter.log[0] == (0x1000, "(a ^ b) + 2 * (a & b)", "a + b", ("mba_identities.add_from_xor_and",))

    def test_emitted_sizes_and_addresses(self):
        b = build([("assign", "r", "(a ^ b) + 2 * (a & b)"), ("assign", "z", "c ^ c")])
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        adapter.rewrite_mlil(context, ENGINE)
        add = context.mlil[0].src
        assert add.operation == MLIL.MLIL_ADD and add.size == 4 and add.address == 0x1000
        assert add.left.operation == MLIL.MLIL_VAR and add.left.size == 4
        zero = context.mlil[1].src
        assert zero.operation == MLIL.MLIL_CONST and zero.size == 4 and zero.constant == 0 and zero.address == 0x1004

    def test_nothing_to_do(self):
        b = build([("assign", "r", "a + b")])
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        assert adapter.rewrite_mlil(context, ENGINE).rewrites == 0
        assert context.mlil is b.mlil and context.mlil_assignments == []
        assert adapter.rewrite_mlil(bn.AnalysisContext(func, None), ENGINE).rewrites == 0
        empty = RewriteEngine([])
        assert adapter.rewrite_mlil(bn.AnalysisContext(func, b.mlil), empty).rewrites == 0

    def test_results_that_cannot_be_emitted_are_skipped(self):
        engine = RewriteEngine([parse_rule("new_var: ?x ^ ?x => zero")])
        b = build([("assign", "r", "a ^ a")])
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        rewriter = adapter.rewrite_mlil(context, engine)
        assert rewriter.rewrites == 0 and rewriter.skipped == 1 and context.mlil is b.mlil

    @pytest.mark.parametrize("rule, text, expected", [
        ("load: [?a + 0].d => [?a].d", "[p + 0].d", "r = [p].d"),
        ("neg: ?x - ?y => ?x + -?y", "a - b", "r = a + -b"),
        ("cmp: ?x - ?y == 0 => ?x == ?y", "a - b == 0", "r = a == b"),
        ("shl: ?x * 2 => ?x << 1", "a * 2", "r = a << 1"),
        ("nested: ~(?x ^ ?y) => ~?x ^ ?y", "~(a ^ b)", "r = ~a ^ b"),
    ])
    def test_emission_of_new_nodes(self, rule, text, expected):
        engine = RewriteEngine([parse_rule(rule)], max_fires=1)
        b = build([("assign", "r", text)])
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        assert adapter.rewrite_mlil(context, engine).rewrites == 1
        assert context.mlil.text() == [expected]

    def test_widths_that_are_not_whole_bytes_are_skipped(self):
        engine = RewriteEngine([parse_rule("odd: ?x ^ ?x => zx(low(?x)::12) ^ zx(low(?x)::12)")])
        b = build([("assign", "r", "a ^ a")])
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        rewriter = adapter.rewrite_mlil(context, engine)
        assert rewriter.skipped == 1 and context.mlil is b.mlil

    def test_unknown_root_size_is_skipped(self):
        b = FunctionBuilder()
        b.start()
        b.assign_index("r", b.mlil.expr(MLIL.MLIL_XOR, b.expr("a"), b.expr("a"), size=0))
        b.finish()
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        rewriter = adapter.rewrite_mlil(context, ENGINE)
        assert rewriter.skipped == 1

    def test_unsupported_operations_are_not_emitted(self):
        rewriter = adapter.MlilRewriter(ENGINE)
        for node in (Call(Var("f"), []), Phi([Var("x#1")]), Var("new"), Opaque("o"), Load(Var("p"))):
            with pytest.raises(adapter._CannotEmit):
                rewriter._check(node, {}, 0, False)
        assert rewriter._check(Load(Var("p")), {Var("p"): object()}, 4, True) is None

    def test_rewrites_inside_opaque_operands(self):
        b = FunctionBuilder()
        b.start()
        b.assign_index("r", b.mlil.expr(MLIL.MLIL_FADD, b.expr("x ^ x"), b.expr("y"), size=4))
        b.finish()
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        rewriter = adapter.rewrite_mlil(context, ENGINE)
        assert rewriter.rewrites == 1
        assert context.mlil.text() == ["r = 0 f+ y"]

    def test_each_expression_is_converted_once(self, monkeypatch):
        b = build([("assign", "r", "((a + b) * (c + d)) + 1")])
        _, func = view_with(b)
        calls = []
        original = adapter.MlilConverter.convert

        def counting(self, instr):
            calls.append(instr.expr_index)
            return original(self, instr)

        monkeypatch.setattr(adapter.MlilConverter, "convert", counting)
        adapter.rewrite_mlil(bn.AnalysisContext(func, b.mlil), ENGINE)
        assert len(calls) == 1

    def test_failures_leave_the_function_untouched(self):
        b = build([("assign", "r", "a ^ a")])
        _, func = view_with(b)
        b.mlil.fail_on["finalize"] = RuntimeError("finalize failed")

        class Context(bn.AnalysisContext):
            pass

        context = Context(func, b.mlil)
        original_translate = b.mlil.translate

        def translate(handler):
            new = original_translate(handler)
            new.fail_on["finalize"] = RuntimeError("finalize failed")
            return new

        b.mlil.translate = translate  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            adapter.rewrite_mlil(context, ENGINE)
        assert context.mlil is b.mlil and context.mlil_assignments == []

    def test_candidate_check_tolerates_broken_instructions(self):
        class Broken:
            @property
            def operation(self):
                raise AttributeError("gone")

        assert adapter.MlilRewriter(ENGINE)._is_candidate(Broken()) is False

    def test_engine_errors_fall_back_to_copies(self):
        class Failing(RewriteEngine):
            def simplify(self, expr, max_iterations=100):
                from il_rewrite.core.errors import ExprError
                raise ExprError("boom")

        b = build([("assign", "r", "a ^ a")])
        _, func = view_with(b)
        context = bn.AnalysisContext(func, b.mlil)
        rewriter = adapter.rewrite_mlil(context, Failing(load_packs(["opaque_predicates"])))
        assert rewriter.rewrites == 0 and context.mlil is b.mlil


def test_tables_cover_every_core_operation():
    # popcount/log2/pow2 only exist inside rules and are always folded to constants before emission.
    assert set(adapter.EMIT_BINARY) | set(adapter.EMIT_UNARY) == set(Op) - META_OPS
    assert adapter.VALUE_OPS >= set(adapter.BINARY)
    assert parse_expr("a") == Var("a")
