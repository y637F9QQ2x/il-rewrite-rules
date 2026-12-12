"""The ``il_rewrite.smtProof`` setting: the plugin hands the optional z3 prover to every verification."""

from __future__ import annotations

import binaryninja as bn
from il_rewrite import smt
from il_rewrite.core.equivalence import PROVED, REFUTED, ProofVerdict

from test_plugin import make_view

HIDDEN = "hidden: ((?x u/ 3) * ?x) == 0x5555 => 0 @ 32"


class FakeProver:
    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = 0

    def __call__(self, problem):
        self.calls += 1
        return self.verdict


def install(monkeypatch, verdict):
    """Make the plugin see a z3 prover that always answers ``verdict``; returns it and the flags asked for."""
    prover = FakeProver(verdict)
    asked = []

    def make_prover(enabled=True, *args, **kwargs):
        asked.append(enabled)
        return prover if enabled else None

    monkeypatch.setattr(smt, "make_prover", make_prover)
    return prover, asked


class TestSmtSetting:
    def test_setting_is_registered_and_read(self, plugin_env):
        schema = bn.Settings.schema["il_rewrite.smtProof"]
        assert schema["type"] == "boolean" and schema["default"] is True and "z3" in schema["description"]
        assert plugin_env.read_config()[0].smt is True
        bn.Settings().set_bool("il_rewrite.smtProof", False)
        assert plugin_env.read_config()[0].smt is False

    def test_user_rules_are_rejected_by_a_confirmed_counterexample(self, plugin_env, monkeypatch):
        install(monkeypatch, ProofVerdict(REFUTED, (("?x", 0x101),)))
        bn.Settings().set_string_list("il_rewrite.userRules", [HIDDEN])
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert "hidden" not in [rule.name for rule in compiled.rule_set.rules]
        assert "found by the SMT solver" in compiled.rule_set.issues[0].message
        assert compiled.guard.prover is not None

    def test_turning_it_off_keeps_the_sampled_verdict(self, plugin_env, monkeypatch):
        prover, asked = install(monkeypatch, ProofVerdict(REFUTED, (("?x", 0x101),)))
        bn.Settings().set_bool("il_rewrite.smtProof", False)
        bn.Settings().set_string_list("il_rewrite.userRules", [HIDDEN])
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert "hidden" in [rule.name for rule in compiled.rule_set.rules]
        assert asked == [False] and prover.calls == 0 and compiled.guard.prover is None

    def test_verify_command_reports_proofs(self, plugin_env, monkeypatch):
        prover, asked = install(monkeypatch, ProofVerdict(PROVED))
        bv = make_view()
        task = plugin_env.cmd_verify_rules(bv)
        assert prover.calls > 0 and asked[-1] is True
        assert any(result.proved for _, _, by_width in task.results for result in by_width.values())
        assert "proved by SMT" in bv.reports[0][2]

    def test_without_z3_nothing_changes(self, plugin_env, monkeypatch):
        monkeypatch.setattr(smt, "_z3", False)
        bn.Settings().set_string_list("il_rewrite.userRules", [HIDDEN])
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert "hidden" in [rule.name for rule in compiled.rule_set.rules] and compiled.guard.prover is None
