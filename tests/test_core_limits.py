"""The invariants between the hard limits of the core."""

from __future__ import annotations

from il_rewrite.core import limits
from il_rewrite.core.config import ITERATIONS_RANGE, SAMPLES_RANGE
from il_rewrite.core.guard import MAX_GUARD_ENTRIES

#: CPython's default recursion limit; tree algorithms use a few frames per level of depth.
DEFAULT_RECURSION_LIMIT = 1000


def test_every_limit_is_exported_and_a_positive_integer():
    constants = {name for name in dir(limits) if name.isupper()}
    assert set(limits.__all__) == constants
    for name in constants:
        value = getattr(limits, name)
        assert isinstance(value, int) and not isinstance(value, bool) and value > 0, name


def test_depths_stay_well_below_the_recursion_limit():
    assert limits.MAX_DEPTH * 4 <= DEFAULT_RECURSION_LIMIT
    assert limits.MAX_PARSE_DEPTH < limits.MAX_DEPTH


def test_sizes_are_consistent():
    assert limits.MAX_PATTERN_NODES <= limits.MAX_NODES
    assert limits.MAX_FORWARD_NODES * limits.MAX_FORWARD_CHAIN <= limits.MAX_NODES
    assert limits.MAX_TOKENS <= limits.MAX_TEXT_LENGTH
    assert limits.MAX_LOAD_SIZE * 8 <= limits.MAX_WIDTH
    assert limits.MAX_LITERAL_DIGITS >= limits.MAX_WIDTH + 2  # a full-width binary literal with its 0b prefix
    assert limits.MAX_WILDCARD_NAME <= limits.MAX_NAME_LENGTH and limits.MAX_RULE_NAME <= limits.MAX_TEXT_LENGTH
    assert limits.MAX_OPAQUE_TAG <= limits.MAX_OPAQUE_TEXT


def test_budgets_are_consistent():
    assert limits.DEFAULT_MAX_FIRES <= limits.MAX_REWRITE_STEPS
    assert limits.MAX_RULES_FILE_BYTES <= limits.MAX_RULES_TEXT  # decoded text never has more characters than bytes
    assert SAMPLES_RANGE[1] <= limits.MAX_SAMPLES  # the largest verifySamples setting
    assert ITERATIONS_RANGE[1] <= limits.MAX_ITERATIONS  # the largest maxIterations setting
    assert MAX_GUARD_ENTRIES > limits.MAX_RULES
