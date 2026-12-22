from __future__ import annotations

import pytest

from il_rewrite.core.config import DEFAULT_SAMPLES, EngineConfig, normalize_config
from il_rewrite.core.limits import MAX_RULES, MAX_TEXT_LENGTH
from il_rewrite.core.rule_packs import DEFAULT_PACKS


def test_defaults():
    config, warnings = normalize_config({})
    assert config == EngineConfig() and warnings == ()
    assert config.packs == DEFAULT_PACKS and config.samples == DEFAULT_SAMPLES and config.annotate


def test_unavailable_settings():
    config, warnings = normalize_config(None)
    assert config == EngineConfig() and warnings == ("settings are unavailable, using defaults",)


def test_packs():
    config, warnings = normalize_config({"packs": ["algebraic", "nope", "algebraic", 5]})
    assert config.packs == ("algebraic",)
    assert any("unknown rule pack 'nope'" in w for w in warnings) and any("non-text" in w for w in warnings)
    assert normalize_config({"packs": "algebraic"})[0].packs == DEFAULT_PACKS
    assert normalize_config({"packs": []})[0].packs == ()


def test_user_rules():
    config, warnings = normalize_config({"userRules": ["a => b", "  ", "x" * (MAX_TEXT_LENGTH + 1), 7]})
    assert config.user_rules == ("a => b",) and len(warnings) == 2
    many, warnings = normalize_config({"userRules": [f"r{i}: ?x => {i}" for i in range(MAX_RULES + 3)]})
    assert len(many.user_rules) == MAX_RULES and any("more than" in w for w in warnings)
    assert f"userRules: more than {MAX_RULES} rules, at least 3 rule(s) ignored" in warnings
    extra = [f"r{i}: ?x => {i}" for i in range(MAX_RULES)] + ["", "late: ?x => 1", "  ", "x" * (MAX_TEXT_LENGTH + 1)]
    assert f"userRules: more than {MAX_RULES} rules, at least 2 rule(s) ignored" in normalize_config(
        {"userRules": extra})[1]
    assert normalize_config({"userRules": None})[0].user_rules == ()


@pytest.mark.parametrize("value, expected, warned", [
    ("  ~/rules.txt  ", "~/rules.txt", False), (5, "", True), ("a\x00b", "", True), ("x" * 5000, "", True), ("", "", False),
])
def test_rules_file(value, expected, warned):
    config, warnings = normalize_config({"rulesFile": value})
    assert config.rules_file == expected and bool(warnings) is warned


def test_booleans_and_numbers():
    config, warnings = normalize_config({
        "verifyUserRules": False, "foldConstants": "yes", "volatileLoads": True, "annotate": 1,
        "verifySamples": 5, "maxIterations": 50.0,
    })
    assert config.verify is False and config.fold_constants is True and config.volatile_loads is True
    assert config.annotate is True and config.samples == 100 and config.max_iterations == 50
    assert len(warnings) == 3
    config, warnings = normalize_config({"verifySamples": True, "maxIterations": 10 ** 9})
    assert config.samples == DEFAULT_SAMPLES and config.max_iterations == 10_000 and len(warnings) == 2
    assert normalize_config({"verifySamples": 2.5})[0].samples == DEFAULT_SAMPLES


def test_rules_key():
    base = EngineConfig()
    assert base.rules_key() == EngineConfig(annotate=False, max_iterations=5).rules_key()
    assert base.rules_key() != EngineConfig(user_rules=("a => b",)).rules_key()
    assert base.rules_key() != EngineConfig(samples=100).rules_key()
