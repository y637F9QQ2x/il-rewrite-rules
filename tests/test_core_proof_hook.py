"""The optional decision-procedure hook of the equivalence checker (``prover``), with stand-in provers.

The real z3 back end is tested in ``test_smt.py``; these tests pin down how
the core treats any prover's answers: proofs mark results, counterexamples
are confirmed by evaluation before a rule is rejected, and anything else
(unknown, errors, bogus models) leaves the sampled verdict.
"""

from __future__ import annotations

import pytest

from il_rewrite.core.config import EngineConfig, normalize_config
from il_rewrite.core.equivalence import (
    PROVED,
    REFUTED,
    UNKNOWN,
    EquivalenceResult,
    ProofProblem,
    ProofVerdict,
    verify_rule,
    verify_rule_widths,
)
from il_rewrite.core.errors import ConfigError
from il_rewrite.core.guard import RuleGuard
from il_rewrite.core.report import render_verification
from il_rewrite.core.rewriter import parse_rule
from il_rewrite.core.ruleset import build_rule_set, make_guard

MBA = "(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y"
# Wrong, but sampling (and the literal pass) cannot find an input: (x u/ 3) * x == 0x5555 only at x = 0x101.
HIDDEN = "((?x u/ 3) * ?x) == 0x5555 => 0 @ 32"


class Recorder:
    """A prover that answers with ``verdict`` (or a function of the problem) and remembers the problems."""

    def __init__(self, verdict):
        self.verdict = verdict
        self.problems = []

    def __call__(self, problem):
        self.problems.append(problem)
        return self.verdict(problem) if callable(self.verdict) else self.verdict


class TestProofs:
    def test_proof_marks_the_result(self):
        prover = Recorder(ProofVerdict(PROVED))
        result = verify_rule(MBA, 32, samples=50, prover=prover)
        assert result.equivalent and result.proved and not result.exhaustive
        assert result.describe().startswith("equivalent at 32 bits (proved with an SMT solver, and checked on ")
        problem = prover.problems[0]
        assert isinstance(problem, ProofProblem) and problem.width == 32 and problem.rule == parse_rule(MBA).text
        assert {key for key, _, _ in problem.symbols} == {"?x", "?y"}
        assert problem.modes == ("saturate",) and problem.guards == ()
        assert problem.lhs.width == 32 and problem.rhs.width == 32  # every width explicit

    def test_shift_rules_are_asked_about_both_conventions(self):
        prover = Recorder(ProofVerdict(PROVED))
        verify_rule("(?x << 1) => ?x + ?x", 32, samples=20, prover=prover)
        assert prover.problems[0].modes == ("saturate", "modulo")

    def test_exhaustive_signatures_are_not_asked(self):
        prover = Recorder(ProofVerdict(PROVED))
        result = verify_rule(MBA, 8, samples=50, prover=prover)
        assert result.exhaustive and not result.proved and prover.problems == []
        assert result.describe() == "equivalent at 8 bits (exhaustively)"

    def test_every_signature_must_be_proved(self):
        # sx(?x) has several operand widths; prove only the identity signature.
        def answer(problem):
            return ProofVerdict(PROVED if problem.lhs.expr.width == 32 else UNKNOWN)

        prover = Recorder(answer)
        result = verify_rule("sx(?x) ^ 0 => sx(?x)", 32, samples=50, prover=prover)
        assert result.equivalent and len(prover.problems) > 1 and not result.proved
        assert verify_rule("sx(?x) ^ 0 => sx(?x)", 32, samples=50, prover=Recorder(ProofVerdict(PROVED))).proved

    def test_single_signature_checks_and_widths(self):
        result = verify_rule(MBA, 64, samples=20, slots=(), prover=Recorder(ProofVerdict(PROVED)))
        assert result.proved
        results = verify_rule_widths(MBA, (8, 16, 32), samples=20, prover=Recorder(ProofVerdict(PROVED)))
        assert [r.proved for r in results.values()] == [False, True, True]
        assert [r.exhaustive for r in results.values()] == [True, False, False]

    def test_unknown_errors_and_odd_answers_leave_the_sampled_verdict(self):
        def boom(problem):
            raise RuntimeError("solver crashed")

        for prover in (Recorder(ProofVerdict(UNKNOWN)), boom, Recorder("proved"), Recorder(None)):
            result = verify_rule(MBA, 32, samples=30, prover=prover)
            assert result.equivalent and not result.proved
            assert "SMT" not in result.describe()

    def test_failures_are_not_handed_to_the_prover(self):
        prover = Recorder(ProofVerdict(PROVED))
        assert not verify_rule("?x + 1 => ?x", 32, samples=20, prover=prover).equivalent
        assert prover.problems == []

    def test_prover_must_be_callable(self):
        with pytest.raises(ConfigError):
            verify_rule(MBA, 32, prover="z3")
        with pytest.raises(ConfigError):
            RuleGuard(100, prover=42)


class TestCounterexamples:
    def test_confirmed_counterexample_rejects_the_rule(self):
        assert verify_rule(HIDDEN, 32, samples=2000).equivalent  # sampling alone misses it
        prover = Recorder(ProofVerdict(REFUTED, (("?x", 0x101),)))
        result = verify_rule(HIDDEN, 32, samples=200, prover=prover)
        assert not result.equivalent and result.solver_counterexample
        assert result.counterexample_dict == {"?x": 0x101} and (result.lhs, result.rhs) == (1, 0)
        assert result.describe().endswith("gives 1 vs 0 (found by the SMT solver)")
        assert result.literal > 0 and result.small > 0

    def test_values_are_reduced_to_the_symbol_width(self):
        prover = Recorder(ProofVerdict(REFUTED, (("?x", 0x101 + (5 << 32)),)))
        result = verify_rule(HIDDEN, 32, samples=50, prover=prover)
        assert not result.equivalent and result.counterexample_dict == {"?x": 0x101}

    @pytest.mark.parametrize("counterexample", [
        (("?x", 3),),  # both sides agree there: the model is wrong, the rule stands
        (("?y", 0x101),),  # unknown symbol
        (("?x", True),),  # not an integer
        (("?x", "0x101"),),
        (),  # missing symbol
    ])
    def test_unconfirmed_counterexamples_are_ignored(self, counterexample):
        result = verify_rule(HIDDEN, 32, samples=50, prover=Recorder(ProofVerdict(REFUTED, counterexample)))
        assert result.equivalent and not result.solver_counterexample

    def test_counterexamples_must_satisfy_constraints_and_guards(self):
        # True rules; the "counterexample" breaks their constraint or guard, though both sides differ there.
        verdict = ProofVerdict(REFUTED, (("?x", 5), ("?c", 0)))
        for rule in ("(?x + ?c:const{ne 0}) != ?x => 1 @ 32", "(?x + ?c:const) != ?x => 1 where ?c != 0 @ 32"):
            result = verify_rule(rule, 32, samples=50, prover=Recorder(verdict))
            assert result.equivalent and not result.solver_counterexample, rule
        result = verify_rule("(?x + ?c:const) != ?x => 1 @ 32", 32, samples=50)
        assert not result.equivalent  # without the condition the same point is a real counterexample

    def test_counterexamples_of_uninterpreted_rules_are_not_replayed(self):
        # A wrong rule about loads that sampling misses would need the solver's memory model to replay.
        verdict = ProofVerdict(REFUTED, (("?a", 1),))
        result = verify_rule("([?a] ^ [?a]) + 0 => 0", 32, samples=50, prover=Recorder(verdict))
        assert result.equivalent and not result.solver_counterexample

    def test_phi_choice_is_used_for_the_replay(self):
        def answer(problem):
            return ProofVerdict(REFUTED, tuple((key, 1) for key, _, _ in problem.symbols), phi_choice=-3)

        # Phi rules are uninterpreted for the replay, so the answer is ignored whatever the choice.
        assert verify_rule("phi(?x, ?x) => ?x", 32, samples=20, prover=Recorder(answer)).equivalent


class TestIntegration:
    def test_rule_set_uses_the_prover_at_load(self):
        prover = Recorder(lambda problem: ProofVerdict(REFUTED, (("?x", 0x101),)) if "u/" in problem.rule
                          else ProofVerdict(PROVED))
        rule_set = build_rule_set([], [HIDDEN, MBA], samples=200, prover=prover)
        assert [entry.rule.text for entry in rule_set.entries] == [parse_rule(MBA, "user_2").text]
        assert "found by the SMT solver" in rule_set.issues[0].message
        verification = dict(rule_set.entries[0].verification)
        assert verification[32].proved and verification[8].exhaustive

    def test_guard_uses_the_prover_for_new_signatures(self):
        prover = Recorder(ProofVerdict(PROVED))
        rule_set = build_rule_set([], [MBA], samples=100, widths=(32,), prover=prover)
        guard = make_guard(rule_set, 100, prover=prover)
        asked = len(prover.problems)
        rule = rule_set.entries[0].rule
        assert guard.allows(rule, 0, 16, ())
        assert len(prover.problems) == asked + 1 and prover.problems[-1].width == 16
        refuting = make_guard(build_rule_set([], [HIDDEN], samples=100, verify=False), 100,
                              prover=Recorder(ProofVerdict(REFUTED, (("?x", 0x101),))))
        hidden = parse_rule(HIDDEN, "user_1")
        assert refuting.allows(hidden, 0, 32, ())  # verification is off: the rule is exempt
        strict = RuleGuard(100, prover=Recorder(ProofVerdict(REFUTED, (("?x", 0x101),))))
        assert not strict.allows(hidden, 0, 32, ())
        assert "found by the SMT solver" in strict.blocked()[0].reason

    def test_verification_report_mentions_proofs(self):
        results = verify_rule_widths(MBA, (8, 32), samples=20, prover=Recorder(ProofVerdict(PROVED)))
        _, text = render_verification("t", [("mba", MBA, results)])
        assert "exhaustive" in text and "proved by SMT, " in text

    def test_describe_of_a_proved_result(self):
        result = EquivalenceResult(True, 32, 10, small=4, literal=2, proved=True)
        assert result.describe() == ("equivalent at 32 bits (proved with an SMT solver, and checked on 10 samples, "
                                     "4 small-value combinations and 2 assignments built from the rule's constants)")

    def test_config_setting(self):
        assert EngineConfig().smt is True
        config, warnings = normalize_config({"smtProof": False})
        assert config.smt is False and warnings == ()
        config, warnings = normalize_config({"smtProof": "yes"})
        assert config.smt is True and warnings == ("smtProof: expected true or false, using true",)
        assert EngineConfig().rules_key() != EngineConfig(smt=False).rules_key()
