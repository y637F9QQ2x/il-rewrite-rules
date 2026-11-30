"""The optional z3 back end (``il_rewrite.smt``); skipped when z3 is not installed.

The translation is checked against the evaluator on random expressions
(the same values must come out, and undefined behaviour must match), then
as a prover: true rules are proved, wrong rules that sampling misses are
refuted, and anything it does not model is "unknown".
"""

from __future__ import annotations

import random
import threading

import pytest

from il_rewrite import smt
from il_rewrite.core.equivalence import PROVED, REFUTED, UNKNOWN, ProofProblem, verify_rule, verify_rule_widths
from il_rewrite.core.errors import EvalError
from il_rewrite.core.evaluate import EvalEnv, compile_expr
from il_rewrite.core.expr import BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var, iter_nodes
from il_rewrite.core.pattern import Constraint, WildConst, WildExpr
from il_rewrite.core.rule_packs import PACK_NAMES, pack_rules

from _gen import random_expr

z3 = pytest.importorskip("z3")

SYMBOL_WIDTH = 128


def problem_for(expr, width, symbols=None, guards=(), modes=("saturate",)):
    if symbols is None:
        keys = {node.name for node in iter_nodes(expr) if isinstance(node, Var)}
        keys |= {"?" + node.name for node in iter_nodes(expr) if isinstance(node, WildExpr)}
        symbols = tuple((key, SYMBOL_WIDTH, ()) for key in sorted(keys))
    return ProofProblem("fuzz", expr, Const(0, width), tuple(guards), width, tuple(symbols), tuple(modes))


def concrete(translator, term, values, phi):
    pairs = [(translator.symbols[key], z3.BitVecVal(value, SYMBOL_WIDTH, translator.ctx)) for key, value in values.items()]
    pairs.append((translator.phi, z3.BitVecVal(phi, 16, translator.ctx)))
    return z3.simplify(z3.substitute(term, *pairs))


def translator_for(expr, width, mode):
    """A function of concrete inputs giving ``(value, defined)`` of ``expr`` through z3."""
    problem = problem_for(expr, width)
    translator = smt._Translator(z3, z3.Context(), problem, mode)
    term, defined = translator.run(expr, width)

    def run(values, phi):
        ok = True if defined is None else z3.is_true(concrete(translator, defined, values, phi))
        if isinstance(term, smt._Store):
            return ("store", concrete(translator, term.addr, values, phi).as_long(),
                    concrete(translator, term.value, values, phi).as_long(), term.size), ok
        return concrete(translator, term, values, phi).as_long(), ok

    return run


def translate(expr, width, mode, values, phi):
    """``(value, defined)`` of ``expr`` through z3, evaluated at concrete inputs."""
    return translator_for(expr, width, mode)(values, phi)


def interpreted(expr):
    return not any(isinstance(node, (Load, Call, Opaque)) for node in iter_nodes(expr))


class TestTranslation:
    def test_random_expressions_agree_with_the_evaluator(self):
        rng = random.Random(20261130)
        checked = undefined = 0
        while checked < 600:
            expr = random_expr(rng, rng.randrange(2, 6))
            if not interpreted(expr):
                continue
            width = rng.choice((1, 7, 8, 16, 32, 64))
            names = {node.name for node in iter_nodes(expr) if isinstance(node, Var)}
            values = {name: rng.choice((0, 1, rng.getrandbits(SYMBOL_WIDTH), (1 << SYMBOL_WIDTH) - 1,
                                        rng.getrandbits(8))) for name in names}
            phi = rng.randrange(64)
            for mode in ("saturate", "modulo"):
                try:
                    expected = compile_expr(expr, width)(EvalEnv(values, width, phi_choice=phi, shift_mode=mode))
                except EvalError:
                    expected = None
                value, ok = translate(expr, width, mode, values, phi)
                assert ok == (expected is not None), (expr, width, mode, values)
                if expected is None:
                    undefined += 1
                else:
                    assert value == expected, (expr, width, mode, values)
            checked += 1
        assert undefined > 20  # divisions by zero, log2(0) and signed overflow were exercised

    @pytest.mark.parametrize("op", [Op.LSL, Op.LSR, Op.ASR, Op.ROL, Op.ROR])
    @pytest.mark.parametrize("width", [1, 3, 8, 13])
    def test_every_shift_amount(self, op, width):
        expr = BinOp(op, Var("a", width), Var("n", 8), width)
        for mode in ("saturate", "modulo"):
            run = translator_for(expr, width, mode)
            for amount in (0, 1, 2, width - 1, width, width + 1, 2 * width, 2 * width + 1, 31, 255):
                for a in (1, (1 << width) - 1, 1 << (width - 1), 0b101 & ((1 << width) - 1)):
                    values = {"a": a, "n": amount}
                    expected = compile_expr(expr, width)(EvalEnv(values, width, shift_mode=mode))
                    assert run(values, 0) == (expected, True), (amount, a, mode)

    def test_meta_operations_and_extensions(self):
        for op in (Op.POPCOUNT, Op.LOG2, Op.POW2, Op.SX, Op.ZX, Op.LOW_PART, Op.BOOL_TO_INT):
            expr = UnaryOp(op, Var("a", 12), 16 if op is not Op.LOW_PART else 8)
            for a in (0, 1, 6, 0x800, 0xFFF, 0x7FF):
                try:
                    expected = compile_expr(expr, 32)(EvalEnv({"a": a}, 32))
                except EvalError:
                    expected = None
                value, ok = translate(expr, 32, "saturate", {"a": a}, 0)
                assert ok == (expected is not None) and (expected is None or value == expected), (op, a)


class TestProofs:
    PROVED_RULES = [
        "(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y",
        "(?x << ?a:const) | (?x u>> ?b:const) => rol(?x, ?a) where ?a + ?b == W, ?a != 0, ?b != 0, ?a u< W",
        "(?x & ?c:const) | (?x & ?d:const{complement ?c}) => ?x",
        "?x & ?c:const{mask 8} => ?x & ?c where ?c != 0",
        "?x + ?c:const{eq 5} => ?x + 5",
        "?x + ?c:const{ne 0} => ?c + ?x",
        "[?a] ^ [?a] => 0",
        "[?a].d = ?x ^ ?x => [?a].d = 0",
        "call(?f, ?x ^ ?x) => call(?f, 0)",
        "phi(?x, ?x) => ?x",
        "?x s/ 1 => ?x",
        "(?x * (?x + 1)) & 1 => 0",
        "ror(rol(?x, ?n), ?n) => ?x",
    ]

    @pytest.mark.parametrize("text", PROVED_RULES)
    def test_true_rules_are_proved(self, text):
        results = verify_rule_widths(text, (16, 32), samples=100, prover=smt.make_prover())
        assert all(result.equivalent and result.proved for result in results.values()), text
        assert "proved with an SMT solver" in results[32].describe()

    @pytest.mark.parametrize("text", [
        "((?x u/ 3) * ?x) == 0x5555 => 0 @ 32",
        "rol(?x, 7) * ?x == 0x777 => 0 @ 32",
    ])
    def test_wrong_rules_sampling_misses_are_refuted(self, text):
        assert verify_rule(text, 32, samples=2000).equivalent
        result = verify_rule(text, 32, samples=200, prover=smt.make_prover())
        assert not result.equivalent and result.solver_counterexample and result.lhs != result.rhs

    def test_counterexamples_come_with_the_failing_convention(self):
        rule = verify_rule  # keep the import used when the module is collected without z3
        problem = problem_for(BinOp(Op.LSL, Var("a", 8), Var("n", 8), 8), 8, modes=("saturate", "modulo"))
        problem = ProofProblem("shift", problem.lhs, Const(0, 8), (), 8, problem.symbols, problem.modes)
        verdict = smt.prove(problem)
        assert verdict.status == REFUTED and verdict.detail == "shift convention saturate" and rule

    def test_undefined_behaviour_must_match(self):
        verdict = smt.prove(ProofProblem("div", BinOp(Op.DIVU, Var("a", 8), Var("a", 8), 8), Const(1, 8), (), 8,
                                         (("a", 8, ()),), ("saturate",)))
        assert verdict.status == REFUTED and dict(verdict.counterexample) == {"a": 0}
        both = BinOp(Op.DIVU, Var("a", 8), Const(0, 8), 8)
        assert smt.prove(ProofProblem("both", both, both, (), 8, (("a", 8, ()),), ("saturate",))).status == PROVED

    def test_stores_compare_addresses_values_and_sizes(self):
        a, v = WildExpr("a", 64), WildExpr("v", 32)
        symbols = (("?a", 64, ()), ("?v", 32, ()))
        same = smt.prove(ProofProblem("s", Store(a, v, 4), Store(a, BinOp(Op.XOR, v, Const(0, 32), 32), 4), (), 32,
                                      symbols, ("saturate",)))
        assert same.status == PROVED
        sized = smt.prove(ProofProblem("s", Store(a, v, 4), Store(a, v, 2), (), 32, symbols, ("saturate",)))
        assert sized.status == REFUTED
        mixed = smt.prove(ProofProblem("s", Store(a, v, 4), v, (), 32, symbols, ("saturate",)))
        assert mixed.status == REFUTED
        moved = smt.prove(ProofProblem("s", Store(a, v, 4), Store(BinOp(Op.ADD, a, Const(1, 64), 64), v, 4), (), 32,
                                       symbols, ("saturate",)))
        assert moved.status == REFUTED

    def test_names_cannot_collide_with_internal_values(self):
        # Variables named like the solver's own constants stay distinct from the phi choice and opaque values.
        names = ("phi", "s1", "uf0", "opaque0")
        for name in names:
            expr = BinOp(Op.SUB, Var(name, 16), Opaque("t", 16), 16)
            problem = ProofProblem("n", expr, Const(0, 16), (), 16, ((name, 16, ()), ("s0", 16, ())), ("saturate",))
            assert smt.prove(problem).status == REFUTED, name
        phi = Phi([Var("a", 16), Var("phi", 16)])
        problem = ProofProblem("p", phi, Var("a", 16), (), 16, (("a", 16, ()), ("phi", 16, ())), ("saturate",))
        assert smt.prove(problem).status == REFUTED

    def test_opaque_values_and_calls_are_uninterpreted(self):
        node = Opaque("&var_10", 32)
        assert smt.prove(ProofProblem("o", BinOp(Op.SUB, node, node, 32), Const(0, 32), (), 32, (),
                                      ("saturate",))).status == PROVED
        other = Opaque("&var_20", 32)
        assert smt.prove(ProofProblem("o", BinOp(Op.SUB, node, other, 32), Const(0, 32), (), 32, (),
                                      ("saturate",))).status == REFUTED
        call = Call(Const(0x401000, 64), [Var("a", 64)])
        swapped = Call(Const(0x401000, 64), [BinOp(Op.ADD, Var("a", 64), Const(0, 64), 64)])
        assert smt.prove(ProofProblem("c", call, swapped, (), 32, (("a", 64, ()),), ("saturate",))).status == PROVED

    def test_bundled_rules_are_proved(self):
        prover = smt.make_prover()
        for pack in PACK_NAMES:
            for rule in pack_rules(pack):
                for width, result in verify_rule_widths(rule, (16, 32, 64), samples=50, prover=prover).items():
                    assert result.equivalent and result.proved, (rule.text, width)


class TestRobustness:
    def test_unsupported_problems_are_unknown(self):
        missing = smt.prove(ProofProblem("m", Var("a", 8), Const(0, 8), (), 8, (), ("saturate",)))
        assert missing.status == UNKNOWN and missing.detail.startswith("not modelled")

        class Odd(Constraint):
            __slots__ = ()

            def check(self, const, bindings):
                return True

            def _key(self):
                return ()

        odd = smt.prove(ProofProblem("c", WildConst("c", (), 8), Const(0, 8), (), 8, (("?c", 8, (Odd(),)),),
                                     ("saturate",)))
        assert odd.status == UNKNOWN
        guard = BinOp(Op.CMPNE, Load(Const(0, 64), 1), Const(0, 8), 8)
        loaded = smt.prove(ProofProblem("g", Var("a", 8), Var("a", 8), (guard,), 8, (("a", 8, ()),), ("saturate",)))
        assert loaded.status == UNKNOWN

    def test_complement_of_a_missing_partner_cannot_be_satisfied(self):
        from il_rewrite.core.pattern import COMPLEMENT_OF

        node = WildConst("c", (COMPLEMENT_OF("d"),), 8)
        verdict = smt.prove(ProofProblem("c", node, Const(0, 8), (), 8, (("?c", 8, (COMPLEMENT_OF("d"),)),),
                                         ("saturate",)))
        assert verdict.status == PROVED  # no assignment satisfies the constraint, as in the sampler

    def test_timeouts_and_budgets(self):
        hard = "(?x & ?y) * (?x | ?y) + (?x & ~?y) * (~?x & ?y) => ?x * ?y @ 64"
        prover = smt.make_prover(timeout_ms=1)
        result = verify_rule(hard, 64, samples=50, prover=prover)
        assert result.equivalent and not result.proved
        spent = smt.make_prover(budget_ms=0)
        result = verify_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", 32, samples=50, prover=spent)
        assert result.equivalent and not result.proved
        problem = problem_for(Var("a", 8), 8)
        assert smt.prove(problem, budget_ms=0).detail == "the time budget of this rule is used up"

    def test_budget_bookkeeping_is_bounded(self, monkeypatch):
        monkeypatch.setattr(smt, "_MAX_RULES_TRACKED", 3)
        monkeypatch.setattr(smt, "_spent", {})
        for index in range(5):
            smt._charge(f"rule {index}", 0.5)
        assert list(smt._spent) == ["rule 2", "rule 3", "rule 4"]
        assert smt._over_budget("rule 4", 400) and not smt._over_budget("rule 4", 600)

    def test_wrong_argument_type(self):
        with pytest.raises(TypeError):
            smt.prove("not a problem")

    def test_solver_errors_are_unknown(self, monkeypatch):
        def broken(*args, **kwargs):
            raise z3.Z3Exception("out of memory")

        monkeypatch.setattr(smt, "_prove", broken)
        assert smt.prove(problem_for(Var("a", 8), 8)).detail == "z3 failed: Z3Exception"

    def test_concurrent_proofs(self):
        prover = smt.make_prover()
        problem = ProofProblem("t", BinOp(Op.XOR, Var("a", 32), Var("a", 32), 32), Const(0, 32), (), 32,
                               (("a", 32, ()),), ("saturate",))
        answers = []
        threads = [threading.Thread(target=lambda: answers.append(prover(problem).status)) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert answers == [PROVED] * 8

    def test_without_z3(self, monkeypatch):
        monkeypatch.setattr(smt, "_z3", False)
        assert not smt.available() and smt.make_prover() is None
        assert smt.prove(problem_for(Var("a", 8), 8)).detail == "z3 is not installed"
        monkeypatch.setattr(smt, "_z3", None)
        import builtins

        real_import = builtins.__import__

        def no_z3(name, *args, **kwargs):
            if name == "z3":
                raise ImportError("no z3 here")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_z3)
        assert not smt.available()

    def test_disabled(self):
        assert smt.make_prover(False) is None and smt.available()
