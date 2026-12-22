"""The rewrite engine's soundness guard: rules are verified at the exact widths they are used at.

A rule is checked when it is loaded at a handful of widths (see
:mod:`.equivalence`), but the matcher can apply it to expressions of any
width, through any spelling of its pattern, with free operands (extension
operands, shift amounts...) of any width.  :class:`RuleGuard` closes that
gap: before a rule rewrites an expression, the engine asks
:meth:`RuleGuard.allows` with the rule, the pattern spelling, the root
width and the operand-width signature of the match.  Signatures that were
verified (or are trusted, see below) are allowed immediately; any other is
verified on first use and the verdict is cached.  A signature that fails is
blocked from then on and listed by :meth:`RuleGuard.blocked`, as is one
whose check runs out of its work budget, and one the check finds the rule
"cannot apply" at (the matcher has matched it, so nothing covers that use).

Trust:

* :meth:`trust_results` registers the signatures a load-time verification
  checked;
* :meth:`trust_standard` trusts a rule at the signatures
  :func:`~.equivalence.checked_signatures` lists for the default widths,
  for every spelling (the bundled packs: the test suite verifies exactly
  those);
* :meth:`exempt` allows a rule everywhere (user rules when verification is
  switched off).

An expression or operand of unknown width (0) cannot be verified, so a
rule never fires there.  The guard is thread-safe.
"""

from __future__ import annotations

import threading
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from .equivalence import DEFAULT_WIDTHS, EquivalenceResult, Prover, VerifyBudget, checked_signatures, verify_rule
from .errors import ConfigError, VerificationStoppedError
from .limits import MAX_SAMPLES, MAX_VERIFY_WORK
from .rewriter import RewriteRule

__all__ = ["RuleGuard", "BlockedUse", "MAX_GUARD_ENTRIES", "DEFAULT_GUARD_WORK"]

#: Most verdicts one guard caches.
MAX_GUARD_ENTRIES = 200_000
#: Default work budget (check steps) of one verification on first use, a few seconds at most.
DEFAULT_GUARD_WORK = MAX_VERIFY_WORK // 8
_MAX_BLOCKED = 1000

Key = Tuple[RewriteRule, int, int, Tuple[int, ...]]


class BlockedUse(NamedTuple):
    """A rule that was stopped from firing, and why."""

    rule: str
    width: int
    operand_widths: Tuple[int, ...]
    variant: int
    reason: str


class RuleGuard:
    """Lazily verifies ``(rule, spelling, width, operand widths)`` combinations."""

    #: :meth:`allows` takes a ``should_stop`` keyword (the rewrite engine passes its caller's stop signal).
    accepts_should_stop = True

    def __init__(self, samples: int = 2000, seed: int = 0, prover: Optional[Prover] = None,
                 work_limit: int = DEFAULT_GUARD_WORK) -> None:
        if isinstance(samples, bool) or not isinstance(samples, int) or not 1 <= samples <= MAX_SAMPLES:
            raise ConfigError(f"samples must be an integer between 1 and {MAX_SAMPLES}")
        if prover is not None and not callable(prover):
            raise ConfigError("prover must be callable")
        if isinstance(work_limit, bool) or not isinstance(work_limit, int) or not 1 <= work_limit <= MAX_VERIFY_WORK:
            raise ConfigError(f"work_limit must be an integer between 1 and {MAX_VERIFY_WORK}")
        self.samples = int(samples)
        #: Check steps one verification on first use may spend (it runs inside a rewrite).
        self.work_limit = int(work_limit)
        self.seed = int(seed)
        #: Optional decision procedure asked about each signature verified on first use.
        self.prover = prover
        self._lock = threading.Lock()
        self._verdicts: Dict[Key, bool] = {}
        self._blocked: Dict[Key, str] = {}
        self._blocked_dropped = 0
        self._standard: Set[RewriteRule] = set()
        self._standard_signatures: Dict[Tuple[RewriteRule, int, int], frozenset] = {}
        self._exempt: Set[RewriteRule] = set()
        self.verified = 0

    # -- trust ---------------------------------------------------------------------

    def trust(self, rule: RewriteRule, variant: int, width: int, slots: Sequence[int]) -> None:
        with self._lock:
            self._store((rule, variant, width, tuple(slots)), True)

    def trust_results(self, rule: RewriteRule, results: Mapping[int, EquivalenceResult]) -> None:
        """Trust every signature a passing load-time verification checked."""
        for width, result in results.items():
            if result.equivalent:
                for variant, slots in result.checked:
                    self.trust(rule, variant, width, slots)

    def trust_standard(self, rule: RewriteRule) -> None:
        """Trust ``rule`` at the signatures the test suite verifies (bundled packs)."""
        with self._lock:
            self._standard.add(rule)

    def exempt(self, rule: RewriteRule) -> None:
        """Allow ``rule`` at every width without verification."""
        with self._lock:
            self._exempt.add(rule)

    # -- queries ---------------------------------------------------------------------

    def allows(self, rule: RewriteRule, variant: int, width: int, slots: Sequence[int],
               should_stop: Optional[Callable[[], bool]] = None) -> bool:
        """Whether ``rule`` may rewrite an expression with this signature (verifying it on first use).

        A check on first use spends at most :attr:`work_limit` steps (see
        :class:`~.equivalence.VerifyBudget`); one that runs out is blocked.
        ``should_stop`` (a callable) interrupts it: the use is refused and no
        verdict is kept, so a later use checks again.
        """
        key: Key = (rule, variant, width, tuple(slots))
        with self._lock:
            verdict = self._verdicts.get(key)
            if verdict is not None:
                return verdict
            if rule in self._exempt:
                return True
            standard = rule in self._standard
        if not width or any(item == 0 for item in key[3]):
            return self._decide(key, False, "an operand of unknown width cannot be verified")
        if standard and width in DEFAULT_WIDTHS and key[3] in self._standard_set(rule, variant, width):
            return self._decide(key, True, "")
        try:
            result = verify_rule(rule, width, self.samples, self.seed, slots=key[3], variant=variant,
                                 prover=self.prover, should_stop=should_stop, budget=VerifyBudget(self.work_limit))
        except VerificationStoppedError as exc:
            if exc.cancelled:
                return False
            return self._decide(key, False, f"could not be verified: {exc}")
        with self._lock:
            self.verified += 1
        if result.vacuous:
            # The matcher has already matched, so a verdict that the rule "cannot apply" covers nothing here.
            return self._decide(key, False, f"not verified for this match: {result.describe()}")
        return self._decide(key, result.equivalent, result.describe())

    def _standard_set(self, rule: RewriteRule, variant: int, width: int) -> frozenset:
        index = (rule, variant, width)
        with self._lock:
            found = self._standard_signatures.get(index)
        if found is None:
            found = frozenset(checked_signatures(rule, width, variant))
            with self._lock:
                if len(self._standard_signatures) < MAX_GUARD_ENTRIES:
                    self._standard_signatures[index] = found
        return found

    def _decide(self, key: Key, verdict: bool, reason: str) -> bool:
        with self._lock:
            new = key not in self._verdicts
            self._store(key, verdict)
            if not verdict:
                if len(self._blocked) < _MAX_BLOCKED:
                    self._blocked.setdefault(key, reason)
                elif new and key in self._verdicts:
                    # Counted once per cached verdict, so the count never exceeds the uses left out.
                    self._blocked_dropped += 1
        return verdict

    def _store(self, key: Key, verdict: bool) -> None:
        if len(self._verdicts) < MAX_GUARD_ENTRIES or key in self._verdicts:
            self._verdicts[key] = verdict

    def blocked(self) -> List[BlockedUse]:
        """Uses that were refused, in the order they were first seen."""
        with self._lock:
            items = list(self._blocked.items())
        return [BlockedUse(rule.name, width, slots, variant, reason) for (rule, variant, width, slots), reason in items]

    @property
    def blocked_dropped(self) -> int:
        """At least this many refused uses were left out of :meth:`blocked` (its list is capped)."""
        with self._lock:
            return self._blocked_dropped

    def verdict(self, rule: RewriteRule, variant: int, width: int, slots: Sequence[int]) -> Optional[bool]:
        """The cached verdict, if any (no verification is started)."""
        with self._lock:
            return self._verdicts.get((rule, variant, width, tuple(slots)))

    def __len__(self) -> int:
        with self._lock:
            return len(self._verdicts)
