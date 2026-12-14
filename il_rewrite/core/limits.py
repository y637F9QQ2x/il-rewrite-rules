"""Hard limits shared by the core modules.

Every parser, tree algorithm and search in the core is bounded by one of
these constants, so hostile or corrupt input costs bounded time and memory
and can never exhaust the Python stack.  Tree depth is capped well below the
default interpreter recursion limit (1000 frames) even for algorithms that
use a few frames per level.
"""

from __future__ import annotations

__all__ = [
    "MAX_WIDTH",
    "MAX_LOAD_SIZE",
    "MAX_DEPTH",
    "MAX_NODES",
    "MAX_NAME_LENGTH",
    "MAX_WILDCARD_NAME",
    "MAX_RULE_NAME",
    "MAX_OPAQUE_TEXT",
    "MAX_OPAQUE_TAG",
    "MAX_CALL_ARGS",
    "MAX_PHI_SOURCES",
    "MAX_CONSTRAINTS",
    "MAX_GUARDS",
    "MAX_VARIANTS",
    "MAX_AC_OPERANDS",
    "MAX_FORWARD_NODES",
    "MAX_FORWARD_CHAIN",
    "MAX_TEXT_LENGTH",
    "MAX_TOKENS",
    "MAX_LITERAL_DIGITS",
    "MAX_PARSE_DEPTH",
    "MAX_PATTERN_NODES",
    "MAX_RULES",
    "MAX_RULES_TEXT",
    "MAX_RULES_FILE_BYTES",
    "MAX_MATCH_STEPS",
    "MAX_REWRITE_STEPS",
    "DEFAULT_MAX_FIRES",
    "MAX_ITERATIONS",
    "MAX_SAMPLES",
    "MAX_RULE_WIDTHS",
    "MAX_VERIFY_WORK",
    "MAX_LEDGER_SITES",
    "MAX_COMMENT_LENGTH",
]

#: Widest value, in bits, an expression node may carry.
MAX_WIDTH = 1024
#: Largest memory access, in bytes, of a load or store.
MAX_LOAD_SIZE = 128
#: Deepest expression tree (a leaf has depth 1).
MAX_DEPTH = 128
#: Largest expression tree, in nodes.
MAX_NODES = 4096
#: Longest variable name.
MAX_NAME_LENGTH = 128
#: Longest wildcard name (without the leading ``?``).
MAX_WILDCARD_NAME = 64
#: Longest rule name.
MAX_RULE_NAME = 128
#: Longest display text of an opaque node.
MAX_OPAQUE_TEXT = 512
#: Longest tag of an opaque node.
MAX_OPAQUE_TAG = 64
#: Most arguments of a call node.
MAX_CALL_ARGS = 64
#: Most sources of a phi node.
MAX_PHI_SOURCES = 64
#: Most constraints on one constant wildcard.
MAX_CONSTRAINTS = 16
#: Most conditions in the ``where`` clause of one rule.
MAX_GUARDS = 16
#: Most alternative spellings generated for one rule pattern.
MAX_VARIANTS = 16
#: Longest associative chain (``a + b + c + ...``) whose sub-chains the engine tries.
MAX_AC_OPERANDS = 8
#: Most nodes one SSA definition may contribute when it is forwarded into a use.
MAX_FORWARD_NODES = 64
#: Longest chain of SSA definitions forwarded into one expression.
MAX_FORWARD_CHAIN = 4
#: Longest pattern or rule text, in characters.
MAX_TEXT_LENGTH = 8192
#: Most tokens in one pattern or rule.
MAX_TOKENS = 4096
#: Most digits in a number literal (enough for a 1024-bit binary literal).
MAX_LITERAL_DIGITS = 1030
#: Deepest syntactic nesting the parser accepts.
MAX_PARSE_DEPTH = 100
#: Largest pattern (either side of a rule), in nodes.
MAX_PATTERN_NODES = 256
#: Most rules in one rule set.
MAX_RULES = 1000
#: Longest rule-set text, in characters.
MAX_RULES_TEXT = 1 << 20
#: Largest rules file read from disk, in bytes.
MAX_RULES_FILE_BYTES = 1 << 20
#: Most matcher steps for one ``match`` call (bounds commutative backtracking).
MAX_MATCH_STEPS = 50_000
#: Most rule applications for one ``RewriteEngine.simplify`` call.
MAX_REWRITE_STEPS = 10_000
#: Default number of times a non-shrinking rule may fire per ``simplify`` call.
DEFAULT_MAX_FIRES = 32
#: Upper bound of ``max_iterations`` accepted by the engine.
MAX_ITERATIONS = 10_000
#: Most samples one equivalence check may draw.
MAX_SAMPLES = 1_000_000
#: Most widths one rule may list after ``@`` (each one is verified separately).
MAX_RULE_WIDTHS = 16
#: Check steps (sample draws and evaluations of both sides of a rule) one ``build_rule_set`` call may spend
#: verifying user and file rules when the caller passes no ``work_limit``; the rules it cannot verify within
#: the budget are not used.  It is sized for the default 2000 samples: all bundled rules together, loaded as
#: user rules, take about a third of it.  A caller that verifies with more samples passes a proportionally
#: larger ``work_limit`` (the plugin does, see ``il_rewrite.plugin.verify_work_limit``).
MAX_VERIFY_WORK = 8_000_000
#: Most annotation sites remembered per binary view.
MAX_LEDGER_SITES = 200_000
#: Longest comment the annotator writes or rewrites.
MAX_COMMENT_LENGTH = 16_384
