"""Bundled rule packs.

Every bundled rule is shrinking (see :func:`~.rewriter.is_shrinking`).  The test suite checks every spelling of
every bundled rule (:attr:`~.rewriter.RewriteRule.variants`) at 8, 16, 32
and 64 bits for every operand-width signature
:func:`~.equivalence.checked_signatures` lists; the plugin trusts exactly
those and verifies any other use lazily (:mod:`.guard`).

* ``opaque_predicates`` and ``mba_identities`` are the two packs of the
  specification (enabled by default in the plugin);
* ``algebraic`` holds common identities (``x + 0``, ``~~x``...);
* ``mba_extended`` holds further mixed boolean-arithmetic identities;
* ``opaque_extended`` holds further always-true/always-false expressions.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Iterable, Mapping, Tuple

from .errors import ConfigError
from .rewriter import RewriteRule, parse_rule

__all__ = [
    "OPAQUE_PREDICATES",
    "MBA_IDENTITIES",
    "ALGEBRAIC_IDENTITIES",
    "MBA_EXTENDED",
    "OPAQUE_EXTENDED",
    "PACKS",
    "PACK_DESCRIPTIONS",
    "PACK_NAMES",
    "DEFAULT_PACKS",
    "pack_rules",
    "load_packs",
]

OPAQUE_PREDICATES: Tuple[str, ...] = (
    "?x ^ ?x => 0",
    "?x | ~?x => -1",
    "?x & ~?x => 0",
    "?x - ?x => 0",
    "?x ^ 0 => ?x",
    "?x | 0 => ?x",
    "?x & -1 => ?x",
)
_OPAQUE_NAMES = ("xor_self", "or_not_self", "and_not_self", "sub_self", "xor_zero", "or_zero", "and_all_ones")

MBA_IDENTITIES: Tuple[str, ...] = (
    "(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y",
    "(?x | ?y) - (?x ^ ?y) => ?x & ?y",
)
_MBA_NAMES = ("add_from_xor_and", "and_from_or_xor")

_ALGEBRAIC: Tuple[Tuple[str, str], ...] = (
    ("add_zero", "?x + 0 => ?x"),
    ("sub_zero", "?x - 0 => ?x"),
    ("mul_one", "?x * 1 => ?x"),
    ("mul_zero", "?x * 0 => 0"),
    ("and_zero", "?x & 0 => 0"),
    ("or_all_ones", "?x | -1 => -1"),
    ("and_self", "?x & ?x => ?x"),
    ("or_self", "?x | ?x => ?x"),
    ("xor_all_ones", "?x ^ -1 => ~?x"),
    ("not_not", "~~?x => ?x"),
    ("neg_neg", "--?x => ?x"),
    ("not_plus_one", "~?x + 1 => -?x"),
    ("neg_minus_one", "-?x - 1 => ~?x"),
    ("neg_not", "-~?x => ?x + 1"),
    ("not_neg", "~-?x => ?x - 1"),
    ("sub_neg", "?x - -?y => ?x + ?y"),
    ("add_neg", "?x + -?y => ?x - ?y"),
    ("xor_cancel", "?x ^ (?y ^ ?x) => ?y"),
    ("shl_zero", "?x << 0 => ?x"),
    ("lsr_zero", "?x u>> 0 => ?x"),
    ("asr_zero", "?x s>> 0 => ?x"),
    ("add_const_const", "(?x + ?a:const) + ?b:const => ?x + (?a + ?b)"),
    ("sub_const_const", "(?x - ?a:const) - ?b:const => ?x - (?a + ?b)"),
    ("add_sub_const", "(?x + ?a:const) - ?b:const => ?x + (?a - ?b)"),
    ("sub_add_const", "(?x - ?a:const) + ?b:const => ?x + (?b - ?a)"),
    ("mul_const_const", "(?x * ?a:const) * ?b:const => ?x * (?a * ?b)"),
    ("and_const_const", "(?x & ?a:const) & ?b:const => ?x & (?a & ?b)"),
    ("or_const_const", "(?x | ?a:const) | ?b:const => ?x | (?a | ?b)"),
    ("xor_const_const", "(?x ^ ?a:const) ^ ?b:const => ?x ^ (?a ^ ?b)"),
    ("and_absorbs_or", "(?x | ?y) & ?x => ?x"),
    ("or_absorbs_and", "(?x & ?y) | ?x => ?x"),
    ("not_and_not", "~?x & ~?y => ~(?x | ?y)"),
    ("not_or_not", "~?x | ~?y => ~(?x & ?y)"),
    ("xor_not_not", "~?x ^ ~?y => ?x ^ ?y"),
    ("zero_minus", "0 - ?x => -?x"),
)

_MBA_EXTENDED: Tuple[Tuple[str, str], ...] = (
    ("add_from_or_and", "(?x | ?y) + (?x & ?y) => ?x + ?y"),
    ("add_from_xor_shl", "(?x ^ ?y) + ((?x & ?y) << 1) => ?x + ?y"),
    ("or_from_xor_and", "(?x ^ ?y) + (?x & ?y) => ?x | ?y"),
    ("xor_from_or_and", "(?x | ?y) - (?x & ?y) => ?x ^ ?y"),
    ("xor_from_add_and", "?x + ?y - 2*(?x & ?y) => ?x ^ ?y"),
    ("or_from_add_and", "?x + ?y - (?x & ?y) => ?x | ?y"),
    ("and_from_add_or", "?x + ?y - (?x | ?y) => ?x & ?y"),
    ("or_from_and_xor", "(?x & ?y) | (?x ^ ?y) => ?x | ?y"),
    ("xor_from_or_nand", "(?x | ?y) & ~(?x & ?y) => ?x ^ ?y"),
    ("xor_from_andnot", "(?x & ~?y) | (~?x & ?y) => ?x ^ ?y"),
    ("sub_from_xor_andnot", "(?x ^ ?y) - 2*(~?x & ?y) => ?x - ?y"),
    ("xor_from_and_or", "(?x & ?y) ^ (?x | ?y) => ?x ^ ?y"),
    ("self_from_and_andnot", "(?x & ?y) | (?x & ~?y) => ?x"),
    ("add_from_or_xor", "2*(?x | ?y) - (?x ^ ?y) => ?x + ?y"),
    ("sub_from_andnot", "(?x & ~?y) - (~?x & ?y) => ?x - ?y"),
)

_OPAQUE_EXTENDED: Tuple[Tuple[str, str], ...] = (
    ("mul_consecutive_even", "(?x * (?x + 1)) & 1 => 0"),
    ("mul_previous_even", "(?x * (?x - 1)) & 1 => 0"),
    ("square_bit1_clear", "(?x * ?x) & 2 => 0"),
    ("or_one_low_bit", "(?x | 1) & 1 => 1"),
    ("or_one_nonzero", "(?x | 1) != 0 => 1"),
    ("or_one_not_zero", "(?x | 1) == 0 => 0"),
    ("mul_consecutive_mod2", "(?x * (?x + 1)) u% 2 => 0"),
    ("mul_previous_mod2", "(?x * (?x - 1)) u% 2 => 0"),
)

ALGEBRAIC_IDENTITIES: Tuple[str, ...] = tuple(text for _, text in _ALGEBRAIC)
MBA_EXTENDED: Tuple[str, ...] = tuple(text for _, text in _MBA_EXTENDED)
OPAQUE_EXTENDED: Tuple[str, ...] = tuple(text for _, text in _OPAQUE_EXTENDED)

#: Pack name -> ((short rule name, rule text), ...).
PACKS: Mapping[str, Tuple[Tuple[str, str], ...]] = MappingProxyType({
    "opaque_predicates": tuple(zip(_OPAQUE_NAMES, OPAQUE_PREDICATES)),
    "mba_identities": tuple(zip(_MBA_NAMES, MBA_IDENTITIES)),
    "algebraic": _ALGEBRAIC,
    "mba_extended": _MBA_EXTENDED,
    "opaque_extended": _OPAQUE_EXTENDED,
})

PACK_DESCRIPTIONS: Mapping[str, str] = MappingProxyType({
    "opaque_predicates": "Self-cancelling expressions: x ^ x, x | ~x, x & ~x, x - x and neutral constants.",
    "mba_identities": "Mixed boolean-arithmetic forms of x + y and x & y.",
    "algebraic": "Neutral and absorbing elements, double negation, two's complement forms, constant "
                 "reassociation, absorption and De Morgan.",
    "mba_extended": "Further mixed boolean-arithmetic forms of +, -, ^, | and &.",
    "opaque_extended": "Always-true and always-false bit tests such as (x * (x + 1)) & 1.",
})

PACK_NAMES: Tuple[str, ...] = tuple(PACKS)
DEFAULT_PACKS: Tuple[str, ...] = ("opaque_predicates", "mba_identities")


def pack_rules(name: str) -> Tuple[RewriteRule, ...]:
    """The rules of one pack, named ``<pack>.<rule>``."""
    entries = PACKS.get(name) if isinstance(name, str) else None
    if entries is None:
        raise ConfigError(f"unknown rule pack {name!r} (known: {', '.join(PACK_NAMES)})")
    return tuple(parse_rule(text, f"{name}.{short}") for short, text in entries)


def load_packs(names: Iterable[str]) -> Tuple[RewriteRule, ...]:
    """Rules of several packs, in the given order (repeated pack names are ignored)."""
    loaded: Dict[str, None] = {}
    rules = []
    for name in names:
        if name in loaded:
            continue
        loaded[name] = None
        rules.extend(pack_rules(name))
    return tuple(rules)
