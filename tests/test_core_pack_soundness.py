"""Every spelling of every bundled rule is verified at the signatures the guard trusts without checking."""

from __future__ import annotations

import pytest

from il_rewrite.core.equivalence import DEFAULT_WIDTHS, checked_signatures, verify_rule
from il_rewrite.core.rule_packs import PACK_NAMES, load_packs

ALL_RULES = load_packs(PACK_NAMES)
CASES = [(rule, variant) for rule in ALL_RULES for variant in range(len(rule.variants))]


@pytest.mark.parametrize("rule, variant", CASES, ids=lambda item: item.name if hasattr(item, "name") else str(item))
def test_every_spelling_at_every_trusted_signature(rule, variant):
    for width in DEFAULT_WIDTHS:
        for signature in checked_signatures(rule, width, variant):
            result = verify_rule(rule, width, 400, slots=signature, variant=variant)
            assert result.equivalent, (rule.text, variant, width, signature, result.describe())


def test_spellings_exist():
    assert sum(len(rule.variants) for rule in ALL_RULES) > len(ALL_RULES)
    assert len(ALL_RULES) == 67
