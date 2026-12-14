"""Seeded fuzzing of every parser and of the search algorithms.

Each parser must either succeed or raise its own :class:`ParseError`; nothing
else (``IndexError``, ``RecursionError``, ``MemoryError``...) may escape.
"""

from __future__ import annotations

import json
import random

import pytest

from _gen import PatternFactory, random_expr, typed_expr
from il_rewrite.core.annotate import LEDGER_FORMAT, Ledger, parse_ledger
from il_rewrite.core.config import EngineConfig, normalize_config
from il_rewrite.core.equivalence import verify_rule
from il_rewrite.core.errors import ParseError, RuleError
from il_rewrite.core.expr import Expr
from il_rewrite.core.lexer import tokenize
from il_rewrite.core.limits import MAX_RULE_WIDTHS
from il_rewrite.core.matcher import match
from il_rewrite.core.pattern import parse_expr, parse_pattern, parse_rule_parts
from il_rewrite.core.rewriter import RewriteEngine, RewriteRule, parse_rule
from il_rewrite.core.rule_packs import PACK_NAMES, PACKS, load_packs
from il_rewrite.core.ruleset import RuleSet, build_rule_set, parse_rules

ITERATIONS = 2500
ALPHABET = "abcxyz?_ 019#`\"\\:;{}[]()<>=!~^&|+-*/%@.,s u\n\t\x00é\ud800"
TOKENS = [
    "?x", "?y", "?c:const", "?v:var", "?e:expr", "{", "}", "ne", "eq", "mask", "complement", "0", "1", "-1", "0xff",
    "+", "-", "*", "u/", "s%", "&", "|", "^", "~", "<<", "u>>", "s>>", "==", "!=", "s<", "u>=", "(", ")", "[", "]",
    ".d", ".q", "=", "=>", "@", "8", "32", ",", ":", "::", "rol", "sx", "zx", "low", "load", "store", "call", "phi",
    "opaque", '"t"', "`n m`", "eax", "eax#2", "name:", "#c", ">>", "/", "<",
]
VALID_RULES = [text for entries in PACKS.values() for _, text in entries] + [
    "m: ?x & 0xffffffff => ?x @ 32",
    "c: (?x & ?a:const) | (?x & ?b:const{complement ?a}) => ?x",
    "s: [?p].d = ?x ^ ?x => [?p].d = 0",
    "p: phi(?a, ?a) => ?a",
    "o: opaque(\"&v\") ^ 0 => opaque(\"&v\")",
]


def _soup(rng: random.Random) -> str:
    return "".join(rng.choice(ALPHABET) for _ in range(rng.randrange(0, 40)))


def _tokens(rng: random.Random) -> str:
    return " ".join(rng.choice(TOKENS) for _ in range(rng.randrange(0, 25)))


def _mutate(rng: random.Random, text: str) -> str:
    chars = list(text)
    for _ in range(rng.randrange(1, 4)):
        action = rng.randrange(4)
        position = rng.randrange(len(chars) + 1)
        if action == 0 and chars:
            del chars[min(position, len(chars) - 1)]
        elif action == 1:
            chars.insert(position, rng.choice(ALPHABET))
        elif action == 2 and chars:
            chars[min(position, len(chars) - 1)] = rng.choice(ALPHABET)
        else:
            chars[position:position] = list(rng.choice(TOKENS))
    return "".join(chars)


def _parse(function, text):
    try:
        return function(text)
    except ParseError as exc:
        assert exc.message
        return None


def test_tokenizer():
    rng = random.Random(42)
    for _ in range(ITERATIONS):
        tokens = _parse(tokenize, _soup(rng))
        if tokens is not None:
            assert tokens[-1].kind == "eof"


@pytest.mark.parametrize("parser", [parse_pattern, parse_expr, parse_rule_parts, parse_rule])
def test_parsers_on_token_soup(parser):
    rng = random.Random(42)
    parsed = 0
    rules = parser in (parse_rule_parts, parse_rule)
    for _ in range(ITERATIONS):
        text = _tokens(rng) if rng.random() < 0.8 else _soup(rng)
        if rules and rng.random() < 0.5:
            text = f"{_tokens(rng)} => {_tokens(rng)}"
        result = _parse(parser, text)
        if result is not None:
            parsed += 1
    assert parsed > 0


def test_rule_parser_on_mutated_rules():
    rng = random.Random(42)
    accepted = 0
    for _ in range(ITERATIONS):
        text = _mutate(rng, rng.choice(VALID_RULES))
        rule = _parse(parse_rule, text)
        if rule is not None:
            accepted += 1
            assert isinstance(rule, RewriteRule)
            assert parse_rule(rule.text) == rule
    assert accepted > 100


def test_deeply_nested_inputs():
    for text in ("(" * 5000, "~" * 5000 + "x", "[" * 3000 + "x" + "]" * 3000, "-" * 6000 + "1", "rol(" * 2000,
                 "x" + " + x" * 1999, "phi(" + "a, " * 3000 + "a)", "?x:const{" + "ne 1, " * 500 + "}"):
        for parser in (parse_pattern, parse_expr, parse_rule_parts):
            with pytest.raises(ParseError):
                parser(text)


def test_rule_files():
    rng = random.Random(42)
    for _ in range(ITERATIONS):
        lines = []
        for _ in range(rng.randrange(0, 6)):
            roll = rng.random()
            if roll < 0.4:
                lines.append(rng.choice(VALID_RULES))
            elif roll < 0.7:
                lines.append(_mutate(rng, rng.choice(VALID_RULES)))
            else:
                lines.append(_soup(rng))
        text = rng.choice(("\n", "\r\n")).join(lines)
        rule_set = parse_rules(text)
        assert isinstance(rule_set, RuleSet)
        assert len(rule_set.rules) + len(rule_set.issues) <= len(text.split("\n")) + 1
        _parse(lambda value: parse_rules(value, strict=True), text)


def _random_json(rng: random.Random, depth: int = 3):
    roll = rng.random()
    if depth <= 0 or roll < 0.3:
        return rng.choice([None, True, False, 0, -1, 1 << 64, (1 << 64) - 1, 3.5, "x", "", rng.getrandbits(40)])
    if roll < 0.65:
        return [_random_json(rng, depth - 1) for _ in range(rng.randrange(4))]
    keys = ["format", "version", "sites", "extra", rng.choice(["a", "b"])]
    return {rng.choice(keys): _random_json(rng, depth - 1) for _ in range(rng.randrange(4))}


def test_ledger_metadata():
    rng = random.Random(42)
    for index in range(ITERATIONS):
        if index % 3 == 0:
            value = {"format": LEDGER_FORMAT, "version": rng.choice([1, 1, 2, True]),
                     "sites": [_random_json(rng, 1) for _ in range(rng.randrange(6))]}
        else:
            value = _random_json(rng)
        ledger, dropped = parse_ledger(value)
        assert isinstance(ledger, Ledger) and dropped >= 0
        assert parse_ledger(json.loads(json.dumps(ledger.to_metadata()))) == (ledger, 0)
        try:
            parse_ledger(value, strict=True)
        except ParseError:
            pass


def test_settings_values():
    rng = random.Random(42)
    keys = ["packs", "userRules", "rulesFile", "verifyUserRules", "verifySamples", "maxIterations", "foldConstants",
            "volatileLoads", "annotate", "other"]
    for _ in range(ITERATIONS):
        raw = {rng.choice(keys): _random_json(rng, 2) for _ in range(rng.randrange(6))}
        if rng.random() < 0.3:
            raw["packs"] = [rng.choice(list(PACK_NAMES) + ["x", ""]) for _ in range(3)]
        config, warnings = normalize_config(raw)
        assert isinstance(config, EngineConfig) and all(isinstance(w, str) for w in warnings)
        assert set(config.packs) <= set(PACK_NAMES)


def test_matcher_never_fails():
    rng = random.Random(42)
    for _ in range(ITERATIONS):
        pattern = PatternFactory(rng).pattern(rng.randrange(1, 5))
        expr = random_expr(rng, rng.randrange(1, 6))
        result = match(pattern, expr, max_steps=rng.choice((10, 1000, 50000)))
        assert result is None or all(isinstance(value, Expr) for value in result.values())


def test_engine_never_fails():
    rng = random.Random(42)
    rules = list(load_packs(PACK_NAMES))
    for _ in range(300):
        factory = PatternFactory(rng)
        pattern = factory.pattern(rng.randrange(2, 4))
        names = sorted(factory.wild)
        replacement = factory.wild[names[0]] if names else pattern
        try:
            rules.append(RewriteRule(pattern, replacement, f"fuzz{len(rules)}"))
        except RuleError:
            continue
    engine = RewriteEngine(rules, max_fires=4, max_steps=200, fold_constants=True)
    for _ in range(ITERATIONS):
        width = rng.choice((8, 32))
        if rng.random() < 0.5:
            expr = typed_expr(rng, rng.randrange(1, 5), width)
        else:
            expr = random_expr(rng, rng.randrange(1, 5), negative_shifts=True)
        result = engine.simplify(expr, max_iterations=rng.choice((1, 10, 100)))
        assert isinstance(result.expr, Expr)
        assert result.reason in ("fixpoint", "max_fires", "max_steps", "max_iterations")


def test_equivalence_checker_never_fails():
    rng = random.Random(42)
    checked = 0
    while checked < 400:
        factory = PatternFactory(rng)
        pattern = factory.pattern(rng.randrange(2, 4))
        names = sorted(factory.wild)
        replacement = factory.wild[rng.choice(names)] if names and rng.random() < 0.7 else random_expr(rng, 2, False)
        try:
            rule = RewriteRule(pattern, replacement, "fuzz")
        except RuleError:
            continue
        result = verify_rule(rule, rng.choice((1, 8, 13, 32, 64)), samples=rng.choice((1, 20, 300)), seed=rng.randrange(100))
        assert isinstance(result.equivalent, bool)
        checked += 1


#: Rules with a constant wildcard ?a, which where clauses may test.
WHERE_BASES = ["h: ?a:const + ?y => ?y + ?a", "k: (?x ^ ?a:const) ^ ?a => ?x", "m: ?x & ?a:const => ?x & ?a",
               "s: (?x << ?a:const) u>> ?a => ?x & (-1 u>> ?a)", "n: ?x * ?a:const{ne 0} => ?a * ?x"]
#: Conditions on ?a (the first seven are valid), then ones that refer to unbound or non-constant wildcards.
GUARDS = ["(?a & 1) == 2", "?a != 0", "?a u< 8", "(?a ^ 0x55) != 1", "?a s> -1", "1", "(?a * ?a) == 0x10000",
          "?a + ?a == W", "?x == ?a", "?c == 3", "?y != 0"]


def _width_list(rng: random.Random) -> str:
    if rng.random() < 0.5:  # plausible: a few common or small widths
        widths = [rng.choice((8, 16, 32, 64, rng.randrange(1, 129))) for _ in range(rng.randrange(1, 20))]
    else:  # hostile: long lists, out of range, huge literals
        choices = [lambda: rng.randrange(1, 1100), lambda: 0, lambda: 1 << 70, lambda: rng.randrange(1, 1025)]
        widths = [rng.choice(choices)() for _ in range(rng.randrange(1, 60))]
    return ", ".join(str(width) for width in widths)


def _inflated(rng: random.Random) -> str:
    """A valid rule with a long where clause and a long '@' list (often out of range or too long), sometimes mutated."""
    if rng.random() < 0.6:
        text = rng.choice(WHERE_BASES)
        text += " where " + ", ".join(rng.choice(GUARDS[:8] if rng.random() < 0.8 else GUARDS)
                                      for _ in range(rng.randrange(1, 20)))
    else:
        text = rng.choice(VALID_RULES).split(" @ ")[0]
    if rng.random() < 0.8:
        text += " @ " + _width_list(rng)
    return _mutate(rng, text) if rng.random() < 0.3 else text


def test_inflated_width_lists_and_where_clauses():
    """Hostile rule texts parse or raise ParseError, and building a rule set from them stays bounded and total."""
    rng = random.Random(42)
    texts = [_inflated(rng) for _ in range(ITERATIONS)]
    parsed = 0
    for text in texts:
        rule = _parse(parse_rule, text)
        if rule is not None:
            parsed += 1
            assert rule.widths is None or len(rule.widths) <= MAX_RULE_WIDTHS
            assert parse_rule(rule.text) == rule
    assert parsed > 100
    for start in range(0, len(texts), 50):
        batch = texts[start:start + 50]
        polls = []
        limit = rng.randrange(1, 300)
        should_stop = (lambda: polls.append(1) or len(polls) >= limit) if rng.random() < 0.5 else None
        rule_set = build_rule_set([], batch, samples=100, work_limit=20_000, should_stop=should_stop)
        counted = sum(1 for text in batch if text.strip() and not text.strip().startswith("#"))
        assert len(rule_set.entries) + len(rule_set.issues) + rule_set.duplicates == counted
        assert all(entry.verified for entry in rule_set.entries)  # an unverified rule is never used
        assert rule_set.interrupted == (should_stop is not None and len(polls) >= limit)


def test_harness_lets_other_errors_through():
    """A bug would surface as an exception other than ParseError; the harness must not swallow it."""
    def broken(text):
        raise TypeError(text)

    with pytest.raises(TypeError):
        _parse(broken, "boom")
