"""IL Rewrite Rules plugin registration: settings, commands, background tasks and the workflow activity.

:func:`register` is idempotent; the package entry point calls it once when
Binary Ninja loads the plugin.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import binaryninja
from binaryninja import (
    Activity,
    BackgroundTaskThread,
    MessageBoxButtonSet,
    MessageBoxIcon,
    PluginCommand,
    Settings,
    SettingsScope,
    Workflow,
)

from . import bn_adapter as adapter
from . import smt
from .core.config import DEFAULT_SAMPLES, ITERATIONS_RANGE, LEVELS, SAMPLES_RANGE, EngineConfig, normalize_config
from .core.equivalence import DEFAULT_WIDTHS, verify_rule_widths
from .core.errors import ConfigError, IlRewriteError, ParseError, VerificationStoppedError
from .core.guard import RuleGuard
from .core.limits import MAX_VERIFY_WORK
from .core.report import (
    AnalysisSummary,
    Finding,
    ReportContext,
    findings_csv,
    findings_json,
    limit_notes,
    md_text,
    render_findings,
    render_rules,
    render_test,
    render_verification,
)
from .core.rewriter import RewriteEngine, RewriteRule, parse_rule
from .core.rule_packs import DEFAULT_PACKS, PACK_DESCRIPTIONS, PACK_NAMES
from .core.ruleset import RuleSet, build_rule_set, format_rules, make_guard
from .fileio import file_signature, read_text_file, write_text_file

__all__ = [
    "register",
    "read_config",
    "verify_work_limit",
    "CompiledRules",
    "RuleCache",
    "CACHE",
    "RewriteLog",
    "REWRITES",
    "LAST_FINDINGS",
    "ACTIVITY_COMPILE_SECONDS",
    "SimplifyTask",
    "VerifyTask",
    "TestRuleTask",
    "CommandTask",
    "cmd_find_function",
    "cmd_find_function_hlil",
    "cmd_find_all",
    "cmd_rewrite_function",
    "cmd_restore_function",
    "cmd_show_rewrites",
    "cmd_reanalyze",
    "cmd_verify_rules",
    "cmd_show_rules",
    "cmd_test_rule",
    "cmd_test_rule_function",
    "cmd_export_rules",
    "cmd_export_findings",
    "cmd_clear_annotations",
    "activity_action",
    "COMMANDS",
    "SETTINGS",
    "GROUP",
    "LEGACY_GROUP",
    "ACTIVITY_NAME",
]

_REGISTERED = False

#: Settings group; every key is ``il_rewrite.<name>``.
GROUP = "il_rewrite"
#: The group earlier releases used.  Each setting lists its old key (``ilRewrite.<name>``) under
#: ``aliases``, Binary Ninja's schema property for deprecated keys, so values saved under the old
#: names (user settings, project settings and databases) keep applying after an upgrade.
LEGACY_GROUP = "ilRewrite"
TITLE = "IL Rewrite Rules"
MENU = "IL Rewrite Rules\\"
ACTIVITY_NAME = "analysis.plugins.ilRewriteRules"
ACTIVITY_TITLE = "IL Rewrite Rules: simplify MLIL"
WORKFLOW_NAMES = ("core.function.metaAnalysis", "core.function.objectiveC")
WORKFLOW_ANCHOR = "core.function.generateMediumLevelIL"
MAX_TOTAL_FINDINGS = 50_000
#: A Find run that comments at least this many functions shows which one it is commenting.
WRITE_PROGRESS_MIN_FUNCTIONS = 64
#: Seconds the workflow activity, on an analysis thread, waits for rules to be verified before it goes on
#: with the rules verified so far (see :func:`activity_action`).
ACTIVITY_COMPILE_SECONDS = 5.0
TEST_RULE_PROMPT = "Rule to test, for example (?x | ?y) - (?x & ?y) => ?x ^ ?y"
_USER_SCOPE_ONLY = ["SettingsProjectScope", "SettingsResourceScope"]
#: Number settings a database (resource scope) may set only up to a cap, ``{name: cap}``: a .bndb from
#: someone else must not be able to raise the cost of verifying the rules it carries.
_RESOURCE_CAPS = {"verifySamples": DEFAULT_SAMPLES}
_LEVEL_NAMES = {"mlil": "MLIL", "hlil": "HLIL"}


def _setting(title: str, kind: str, default: Any, description: str, **extra: Any) -> dict:
    properties = {"title": title, "type": kind, "default": default, "description": description}
    properties.update(extra)
    return properties


#: ``(name, schema)`` of every setting; :data:`SETTINGS` adds the group prefix and the old key as an alias.
_DEFINITIONS: Tuple[Tuple[str, dict], ...] = (
    ("packs", _setting(
        "Rule packs", "array", list(DEFAULT_PACKS),
        "Bundled rule packs to apply. The test suite checks every bundled rule at 8, 16, 32 and 64 bits; at any "
        "other width a rule is checked the first time it would fire there.",
        enum=list(PACK_NAMES), enumDescriptions=[PACK_DESCRIPTIONS[name] for name in PACK_NAMES], sorted=False,
    )),
    ("userRules", _setting(
        "User rules", "array", [],
        "Extra rules, one per entry, written as 'name: pattern => replacement' (the name is optional), "
        "for example 'mine: (?x | ?y) - (?x & ?y) => ?x ^ ?y'. Wildcards: ?x (any expression), ?x:var, "
        "?c:const{ne 0, mask 8, eq 5, complement ?d}, ?x::32 (a width). Add 'where ?a + ?b == W' for conditions "
        "on constants and '@ 32' to restrict a rule to some widths. Reanalyze functions after changing rules.",
        sorted=False,
    )),
    ("rulesFile", _setting(
        "Rules file", "string", "",
        "Path of a UTF-8 text file with one rule per line ('#' starts a comment). Leave empty for none. The file "
        "is read again when it changes.",
        ignore=_USER_SCOPE_ONLY, uiSelectionAction="file",
    )),
    ("verifyUserRules", _setting(
        "Verify user rules", "boolean", True,
        "Before using a user or file rule, compare both sides on random inputs (exhaustively where the inputs "
        "are small) at 8, 16, 32 and 64 bits, or at the widths listed after '@', with every width of extension "
        "operands and shift amounts; reject the rule if they ever differ. Uses at other widths are checked the "
        "first time they occur. Turn off only for rules you have proven yourself.",
        ignore=_USER_SCOPE_ONLY,
    )),
    ("smtProof", _setting(
        "Prove rules with z3", "boolean", True,
        "If the z3 Python package (z3-solver) can be imported by Binary Ninja's Python, also ask z3 to prove "
        "every rule check that sampling passed (at most 1 s per check and 8 s per rule in a session). Proved checks are "
        "reported as proved; a counterexample z3 finds rejects the rule once evaluating both sides confirms it. "
        "Without z3 this setting has no effect.",
    )),
    ("verifySamples", _setting(
        "Verification samples", "number", DEFAULT_SAMPLES,
        "Random samples per width and operand-width combination used to verify a rule. A value stored in a "
        f"database (resource scope) is capped at {DEFAULT_SAMPLES}. Verifying the user and file rules of one "
        "load is bounded by a work budget that grows with this value; a rule it does not reach is reported as "
        "'not verified' and not used.",
        minValue=SAMPLES_RANGE[0], maxValue=SAMPLES_RANGE[1],
    )),
    ("maxIterations", _setting(
        "Maximum rounds", "number", 100,
        "Rewriting rounds per expression before the engine stops.",
        minValue=ITERATIONS_RANGE[0], maxValue=ITERATIONS_RANGE[1],
    )),
    ("foldConstants", _setting(
        "Fold constants", "boolean", True,
        "Evaluate operations whose operands are all constants (for example 0 + 5 after a rule fired).",
    )),
    ("volatileLoads", _setting(
        "Treat loads as volatile", "boolean", False,
        "Never treat two memory reads as equal (for memory-mapped I/O); rules that repeat a wildcard then "
        "do not match across loads.",
    )),
    ("forwardTemporaries", _setting(
        "Look through temporaries", "boolean", True,
        "Also match MLIL expressions together with the single-use temporaries they read (through MLIL SSA), so "
        "code spread over several statements, such as t = a & b; return (a ^ b) + t * 2, is found. A result is "
        "reported, or emitted by the rewrite activity, only when it is smaller than simplifying each statement "
        "on its own.",
    )),
    ("analysisLevel", _setting(
        "Find commands analyse", "string", "mlil",
        "IL that 'Find Simplifications' examines. HLIL already has single-use temporaries folded in, which is "
        "what the decompiler shows; the MLIL rewrite activity always works on MLIL.",
        enum=list(LEVELS), enumDescriptions=["Medium Level IL", "High Level IL (the decompiler output)"],
    )),
    ("annotate", _setting(
        "Annotate findings", "boolean", True,
        "Write a comment at every simplified expression when a Find Simplifications command runs. "
        "Earlier annotations are replaced; your own comment text is kept. One Undo removes them.",
    )),
)


#: ``(key, schema)`` as registered: ``il_rewrite.<name>``, with the earlier ``ilRewrite.<name>`` as an alias.
SETTINGS: Tuple[Tuple[str, dict], ...] = tuple(
    (f"{GROUP}.{name}", dict(properties, aliases=[f"{LEGACY_GROUP}.{name}"])) for name, properties in _DEFINITIONS
)


# ---------------------------------------------------------------------------
# configuration and compiled rules
# ---------------------------------------------------------------------------


def read_config(view: Any = None) -> Tuple[EngineConfig, Tuple[str, ...]]:
    """Current settings (resource-scoped to ``view`` when given), validated.

    A number in :data:`_RESOURCE_CAPS` that comes from the database
    (resource scope) is lowered to its cap, with a warning; the analyst's own
    (user scope) value is used as it is.
    """
    settings = Settings()
    raw: Dict[str, Any] = {}
    notes: List[str] = []
    for key, properties in SETTINGS:
        short = key.split(".", 1)[1]
        kind = properties["type"]
        try:
            if kind == "array":
                raw[short] = settings.get_string_list(key, view)
            elif kind == "boolean":
                raw[short] = settings.get_bool(key, view)
            elif kind == "number" and short in _RESOURCE_CAPS:
                raw[short] = _capped_integer(settings, key, short, view, notes)
            elif kind == "number":
                raw[short] = settings.get_integer(key, view)
            else:
                raw[short] = settings.get_string(key, view)
        except Exception:  # noqa: BLE001 - an unreadable setting falls back to its default
            continue
    config, warnings = normalize_config(raw)
    return config, tuple(notes) + warnings


def _capped_integer(settings: Any, key: str, short: str, view: Any, notes: List[str]) -> int:
    """The integer setting ``key``, lowered to its cap in :data:`_RESOURCE_CAPS` when the database sets it."""
    value, scope = settings.get_integer_with_scope(key, view)
    cap = _RESOURCE_CAPS[short]
    # A shared project's settings are as untrusted as a database's (see _USER_SCOPE_ONLY).
    where = {SettingsScope.SettingsResourceScope: "database", SettingsScope.SettingsProjectScope: "project"}.get(scope)
    if where is not None and value > cap:
        notes.append(f"{short}: this {where} sets {value}, but a {where} may set at most {cap}; using {cap}")
        return cap
    return value


def verify_work_limit(samples: int) -> int:
    """Work budget (check steps) for verifying the user and file rules of one compile at ``samples`` samples.

    The core default, :data:`~.core.limits.MAX_VERIFY_WORK`, is sized for
    :data:`~.core.config.DEFAULT_SAMPLES`.  The cost of a check grows with
    the sample count, so the budget is scaled by ``samples /
    DEFAULT_SAMPLES``, rounded up: rule sets that verify at the default count
    also verify at a higher one.  A database cannot raise the count above the
    default (:func:`read_config`), and every compile here polls a stop signal
    (a task's Cancel button, or the activity's deadline).
    """
    return MAX_VERIFY_WORK * max(1, -(-int(samples) // DEFAULT_SAMPLES))


@dataclass(frozen=True)
class CompiledRules:
    rule_set: RuleSet
    engine: RewriteEngine
    warnings: Tuple[str, ...] = ()
    guard: Optional[RuleGuard] = None

    def blocked(self) -> Tuple[str, ...]:
        """Descriptions of rule uses the guard refused."""
        if self.guard is None:
            return ()
        lines = []
        for use in self.guard.blocked():
            widths = f" (operand widths {', '.join(str(w) for w in use.operand_widths)})" if use.operand_widths else ""
            lines.append(f"{use.rule} at {use.width} bits{widths}: {use.reason}")
        return tuple(lines)

    def blocked_dropped(self) -> int:
        """At least this many refused uses are missing from :meth:`blocked` (the guard's list is capped)."""
        return 0 if self.guard is None else self.guard.blocked_dropped


def compile_rules(config: EngineConfig, should_stop: Optional[Callable[[], bool]] = None,
                  progress: Optional[Callable[[int, int], None]] = None) -> CompiledRules:
    """Build (and verify) the active rule set described by ``config``.

    ``should_stop`` and ``progress`` go to :func:`~.core.ruleset.build_rule_set`: once ``should_stop``
    returns true, the user and file rules not verified yet are left out and the set is marked
    :attr:`~.core.ruleset.RuleSet.interrupted`.  The work budget of the verification scales with
    ``config.samples`` (:func:`verify_work_limit`).
    """
    warnings: List[str] = []
    file_text: Optional[str] = None
    if config.rules_file:
        try:
            file_text = read_text_file(config.rules_file)
        except (ConfigError, ParseError) as exc:
            warnings.append(f"rules file: {exc}")
    prover = smt.make_prover(config.smt)
    rule_set = build_rule_set(config.packs, config.user_rules, file_text, verify=config.verify, samples=config.samples,
                              prover=prover, should_stop=should_stop, progress=progress,
                              work_limit=verify_work_limit(config.samples))
    guard = make_guard(rule_set, config.samples, prover=prover)
    engine = RewriteEngine(rule_set.rules, fold_constants=config.fold_constants, guard=guard)
    return CompiledRules(rule_set, engine, tuple(warnings), guard)


class RuleCache:
    """Compiled rule sets keyed by configuration (thread-safe; the workflow runs concurrently).

    The lock guards only the bookkeeping, never a compile: the first caller
    for a configuration compiles it while later callers wait for that
    compile, each polling its own stop signal.  :meth:`clear`, which the UI
    thread calls, therefore never waits for a compile, and a compile that
    finishes after a :meth:`clear` is not stored.
    """

    LIMIT = 8
    #: Seconds between two polls of the stop signal of a caller that waits for another thread's compile.
    POLL_SECONDS = 0.05

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[tuple, CompiledRules] = {}
        self._pending: Dict[tuple, threading.Event] = {}
        self._generation = 0

    def get(self, config: EngineConfig, should_stop: Optional[Callable[[], bool]] = None,
            progress: Optional[Callable[[int, int], None]] = None, accept_partial: bool = False) -> CompiledRules:
        """The compiled rules for ``config``, compiled on first use.

        ``should_stop`` is polled while this call compiles, or waits for
        another thread to compile, the same configuration.  Once it returns
        true the result leaves out the user and file rules not verified yet
        (:attr:`~.core.ruleset.RuleSet.interrupted`).  Such a partial result
        is stored, and a stored one returned, only with ``accept_partial``
        (the workflow activity); every other caller compiles the full set,
        which then replaces it.  ``progress`` receives ``(number, total)``
        before each user or file rule is verified.
        """
        signature = file_signature(config.rules_file) if config.rules_file else None
        key = (config.rules_key(), signature, config.fold_constants)
        while True:
            with self._lock:
                found = self._entries.get(key)
                if found is not None and (accept_partial or not found.rule_set.interrupted):
                    return found
                pending = self._pending.get(key)
                if pending is None:
                    pending = self._pending[key] = threading.Event()
                    generation = self._generation
                    break
            if not self._wait(pending, should_stop):
                # Stopped while another thread compiles: do not wait any longer.  With the stop signal already
                # raised this compile leaves out every rule that still needs verifying (it fails closed).
                with self._lock:
                    generation = self._generation
                compiled = self._compile(config, should_stop, progress)
                self._store(key, compiled, generation, accept_partial)
                return compiled
        try:
            compiled = self._compile(config, should_stop, progress)
            self._store(key, compiled, generation, accept_partial)
        finally:
            with self._lock:
                if self._pending.get(key) is pending:
                    del self._pending[key]
            pending.set()
        return compiled

    def _wait(self, pending: threading.Event, should_stop: Optional[Callable[[], bool]]) -> bool:
        """Wait for another thread's compile; ``False`` when ``should_stop`` returned true first."""
        while not pending.wait(self.POLL_SECONDS):
            if should_stop is not None and should_stop():
                return False
        return True

    @staticmethod
    def _compile(config: EngineConfig, should_stop: Optional[Callable[[], bool]],
                 progress: Optional[Callable[[int, int], None]]) -> CompiledRules:
        options: Dict[str, Any] = {}
        if should_stop is not None:
            options["should_stop"] = should_stop
        if progress is not None:
            options["progress"] = progress
        return compile_rules(config, **options)

    def _store(self, key: tuple, compiled: CompiledRules, generation: int, accept_partial: bool) -> None:
        partial = compiled.rule_set.interrupted
        with self._lock:
            if generation != self._generation or (partial and not accept_partial):
                return  # cleared meanwhile, or a cancelled compile: the next caller compiles again
            current = self._entries.get(key)
            if current is not None and partial and not current.rule_set.interrupted:
                return  # never replace a full set with a partial one
            if current is None and len(self._entries) >= self.LIMIT:
                self._entries.pop(next(iter(self._entries)))
            self._entries[key] = compiled
        for warning in compiled.warnings:
            binaryninja.log_warn(f"{TITLE}: {warning}")
        for issue in compiled.rule_set.issues:
            binaryninja.log_warn(f"{TITLE}: {issue.describe()}")
        if partial:
            skipped = sum(1 for issue in compiled.rule_set.issues if issue.message.startswith("not verified"))
            binaryninja.log_warn(
                f"{TITLE}: verifying the rules took too long during analysis, so {skipped} rule(s) that were not "
                "verified yet are not applied. Run 'Reanalyze with Current Rules' to verify every rule in a "
                "background task and then reanalyze."
            )

    def clear(self) -> None:
        """Forget every compiled set; compiles in progress finish without being stored (this never waits for one)."""
        with self._lock:
            self._generation += 1
            self._entries.clear()
            self._pending.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


CACHE = RuleCache()


def _view_key(bv: Any) -> Any:
    """A key that identifies one open binary across the wrapper objects the API hands out."""
    try:
        session = bv.file.session_id
        if isinstance(session, int) and not isinstance(session, bool):
            return ("session", session)
    except Exception:  # noqa: BLE001
        pass
    try:
        return ("file", str(bv.file.filename))
    except Exception:  # noqa: BLE001
        return ("object", id(bv))


class RewriteLog:
    """What the workflow activity rewrote, per function (in memory, for this session; thread-safe).

    At most :data:`MAX_ENTRIES` rewrites are kept per function, together with
    the real number (:meth:`total`).  Past :data:`MAX_FUNCTIONS` functions the
    record of the oldest one is dropped; :meth:`dropped` then says so (up to
    :data:`MAX_DROPPED` such functions are remembered), so the report does not
    claim that nothing was rewritten there.
    """

    MAX_FUNCTIONS = 20_000
    MAX_ENTRIES = 2_000
    MAX_DROPPED = 100_000

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[Tuple[Any, int], Tuple[Tuple[int, str, str, Tuple[str, ...]], ...]] = {}
        self._totals: Dict[Tuple[Any, int], int] = {}
        self._dropped: Dict[Tuple[Any, int], None] = {}
        self._warned = False

    def record(self, bv: Any, start: int, entries: Sequence[Tuple[int, str, str, Tuple[str, ...]]]) -> bool:
        """Remember ``entries`` for a function; ``True`` when they differ from what was recorded before."""
        key = (_view_key(bv), start)
        total = len(entries)
        items = tuple(entries[: self.MAX_ENTRIES])
        evicted = False
        with self._lock:
            previous = self._entries.get(key)
            previous_total = self._totals.get(key, 0)
            self._dropped.pop(key, None)
            if not items:
                self._entries.pop(key, None)
                self._totals.pop(key, None)
                return previous is not None
            if previous is None and len(self._entries) >= self.MAX_FUNCTIONS:
                oldest = next(iter(self._entries))
                self._entries.pop(oldest)
                self._totals.pop(oldest, None)
                if len(self._dropped) >= self.MAX_DROPPED:
                    self._dropped.pop(next(iter(self._dropped)))
                self._dropped[oldest] = None
                evicted, self._warned = not self._warned, True
            self._entries[key] = items
            self._totals[key] = total
            changed = previous != items or previous_total != total
        if evicted:
            binaryninja.log_warn(
                f"{TITLE}: the session record of IL rewrites is full ({self.MAX_FUNCTIONS} functions); the records "
                "of the oldest functions are dropped (reanalyze a function to record its rewrites again)"
            )
        return changed

    def entries(self, bv: Any, start: int) -> Tuple[Tuple[int, str, str, Tuple[str, ...]], ...]:
        """The rewrites kept for a function (at most :data:`MAX_ENTRIES`)."""
        with self._lock:
            return self._entries.get((_view_key(bv), start), ())

    def total(self, bv: Any, start: int) -> int:
        """How many rewrites were recorded for a function, including those beyond :data:`MAX_ENTRIES`."""
        with self._lock:
            return self._totals.get((_view_key(bv), start), 0)

    def dropped(self, bv: Any, start: int) -> bool:
        """Whether the record of a function was dropped because the session record was full."""
        with self._lock:
            return (_view_key(bv), start) in self._dropped

    def count(self, bv: Any, starts: Sequence[int]) -> int:
        view = _view_key(bv)
        with self._lock:
            return sum(self._totals.get((view, start), 0) for start in starts)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._totals.clear()
            self._dropped.clear()
            self._warned = False


REWRITES = RewriteLog()


class _LastFindings:
    """The findings of the last Find report per binary, for Export Last Findings."""

    LIMIT = 16

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: Dict[Any, Tuple[str, Tuple[Finding, ...]]] = {}
        self._notes: Dict[Any, Tuple[str, ...]] = {}

    def store(self, bv: Any, title: str, findings: Sequence[Finding], notes: Sequence[str] = ()) -> None:
        """Remember the findings of a report; ``notes`` say why they are incomplete (a limit stopped the run)."""
        key = _view_key(bv)
        with self._lock:
            self._items.pop(key, None)
            self._notes.pop(key, None)
            if len(self._items) >= self.LIMIT:
                oldest = next(iter(self._items))
                self._items.pop(oldest)
                self._notes.pop(oldest, None)
            self._items[key] = (title, tuple(findings))
            if notes:
                self._notes[key] = tuple(notes)

    def get(self, bv: Any) -> Optional[Tuple[str, Tuple[Finding, ...]]]:
        with self._lock:
            return self._items.get(_view_key(bv))

    def notes(self, bv: Any) -> Tuple[str, ...]:
        """Why the stored findings of ``bv`` are incomplete (empty when they are complete)."""
        with self._lock:
            return self._notes.get(_view_key(bv), ())

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._notes.clear()


LAST_FINDINGS = _LastFindings()


def _report(bv: Any, title: str, markdown: str, plaintext: str) -> None:
    try:
        bv.show_markdown_report(title, markdown, plaintext)
    except Exception:  # noqa: BLE001 - fall back to the log when no report can be shown
        binaryninja.log_info(plaintext)


def _message(text: str, error: bool = False) -> None:
    icon = MessageBoxIcon.ErrorIcon if error else MessageBoxIcon.InformationIcon
    try:
        binaryninja.show_message_box(TITLE, text, MessageBoxButtonSet.OKButtonSet, icon)
    except Exception:  # noqa: BLE001 - headless: the log line below still records it
        pass
    (binaryninja.log_error if error else binaryninja.log_info)(f"{TITLE}: {text}")


def _log_exception(what: str) -> None:
    binaryninja.log_error(f"{TITLE}: {what} failed:\n{traceback.format_exc()}")


def _verifying(number: int, total: int) -> str:
    """Progress text while user and file rules are verified."""
    return f"{TITLE}: verifying user rule {number} of {total}"


def _compile_in(task: Any, config: EngineConfig) -> CompiledRules:
    """The compiled rules for a command task: cancellable with the task, which shows the progress."""
    if task is None:
        return CACHE.get(config)

    def progress(number: int, total: int) -> None:
        task.progress = _verifying(number, total)

    return CACHE.get(config, should_stop=lambda: bool(task.cancelled), progress=progress)


def _context(compiled: CompiledRules, notes: Sequence[str], level: str, **extra: Any) -> ReportContext:
    return ReportContext(
        rules_active=len(compiled.rule_set.entries),
        rejected=tuple(issue.describe() for issue in compiled.rule_set.issues),
        notes=tuple(notes) + compiled.warnings,
        blocked=compiled.blocked(),
        level=_LEVEL_NAMES.get(level, level.upper()),
        **extra,
    )


# ---------------------------------------------------------------------------
# background tasks
# ---------------------------------------------------------------------------


class SimplifyTask(BackgroundTaskThread):
    """Find simplifications in functions, show them and (optionally) annotate them. The IL is not changed."""

    def __init__(self, bv: Any, functions: Optional[Sequence[Any]] = None, title: str = TITLE,
                 engine: Optional[RewriteEngine] = None, annotate: Optional[bool] = None,
                 level: Optional[str] = None, report: bool = True, parent: Any = None) -> None:
        # A task nested in Test a Rule follows its parent's Cancel, so it shows no Cancel of its own.
        super().__init__(f"{TITLE}: starting", parent is None)
        self.parent = parent
        self.bv = bv
        self.functions = None if functions is None else list(functions)
        self.title = title
        self.engine = engine
        self.annotate = annotate
        self.level = level
        self.report = report
        self.findings: List[Finding] = []
        self.summary = AnalysisSummary()
        self.annotated = 0
        #: Cancel was pressed while comments were written (the analysis itself was complete).
        self.comments_cancelled = False
        self.markdown = ""
        self.plaintext = ""

    def run(self) -> None:
        try:
            self._run()
        except Exception:  # noqa: BLE001 - a background task must never take the UI down
            _log_exception("simplification")

    def stopped(self) -> bool:
        return bool((self.parent or self).cancelled)

    def report_progress(self, text: str) -> None:
        (self.parent or self).progress = text

    def compile_progress(self, number: int, total: int) -> None:
        self.report_progress(_verifying(number, total))

    def analyse(self, config: EngineConfig, engine: Any) -> Tuple[List[Any], AnalysisSummary]:
        level = self.level or config.level
        functions = self.functions if self.functions is not None else list(self.bv.functions)
        analyses = []
        expressions = errors = budget = no_il = forwarded = 0
        cancelled = truncated = False
        total = total_limit = 0
        function_limited: List[str] = []
        node_limited: List[str] = []
        for index, func in enumerate(functions):
            if self.stopped():
                cancelled = True
                break
            self.report_progress(f"{TITLE}: function {index + 1} of {len(functions)}")
            analysis = adapter.analyze_function(
                func, engine, config.max_iterations, config.volatile_loads, cancelled=self.stopped,
                forward=config.forward, level=level,
            )
            analyses.append(analysis)
            expressions += analysis.expressions
            errors += analysis.errors
            budget += analysis.budget_exhausted
            no_il += int(analysis.no_il)
            forwarded += analysis.forwarded
            total += len(analysis.findings)
            truncated = truncated or analysis.truncated
            if analysis.truncated:
                limit = getattr(analysis, "limit", "")
                (node_limited if limit == adapter.LIMIT_NODES else function_limited).append(
                    f"{adapter.function_name(func)} at {adapter.function_start(func):#x}")
            if analysis.cancelled:
                cancelled = True
                break
            # The limit stops the run only when functions remain: a run that reaches it on its last function is complete.
            if total >= MAX_TOTAL_FINDINGS and index + 1 < len(functions):
                truncated = True
                total_limit = MAX_TOTAL_FINDINGS
                break
        findings = sum((len(analysis.findings) for analysis in analyses), 0)
        summary = AnalysisSummary(len(analyses), expressions, findings, errors, budget, truncated, cancelled, no_il,
                                  forwarded, total_limit=total_limit,
                                  not_reached=len(functions) - len(analyses) if total_limit else 0,
                                  function_limited=tuple(function_limited), node_limited=tuple(node_limited))
        return analyses, summary

    def _run(self) -> None:
        config, warnings = read_config(self.bv)
        for warning in warnings:
            binaryninja.log_warn(f"{TITLE}: {warning}")
        # Verifying user rules can take long: it stops when the task is cancelled (the analysis below then
        # reports the run as cancelled).
        compiled = CACHE.get(config, should_stop=self.stopped, progress=self.compile_progress)
        engine = self.engine if self.engine is not None else compiled.engine
        annotate = config.annotate if self.annotate is None else self.annotate
        level = self.level or config.level
        analyses, self.summary = self.analyse(config, engine)
        notes = list(warnings)
        if annotate and analyses and not self.summary.cancelled:
            ledger = adapter.load_ledger(self.bv)
            if ledger.read_only:
                # A newer version of the plugin owns the comments: report only, and leave its ledger alone.
                notes.append(f"comments not written: {adapter.NEWER_LEDGER_MESSAGE}")
            else:
                written = self._write_comments(analyses, ledger)
                if written < len(analyses):
                    self.comments_cancelled = True
                    notes.append(f"comments written for {written} of {len(analyses)} function(s) (cancelled)")
        self.findings = [finding for analysis in analyses for finding in analysis.findings]
        starts = [adapter.function_start(analysis.function) for analysis in analyses]
        context = _context(
            compiled, notes, level, report_only=True,
            annotated=self.annotated if annotate and not self.summary.cancelled else None,
            annotate_requested=bool(annotate), workflow_rewrites=REWRITES.count(self.bv, starts),
        )
        self.markdown, self.plaintext = render_findings(self.title, self.findings, self.summary, context=context)
        limits = limit_notes(self.summary)
        LAST_FINDINGS.store(self.bv, self.title, self.findings, limits)
        if self.report:
            _report(self.bv, self.title, self.markdown, self.plaintext)
        binaryninja.log_info(
            f"{TITLE}: {len(self.findings)} simplification(s) in {len(analyses)} function(s)"
            + (" (cancelled)" if self.summary.cancelled else "")
            + (" (writing comments cancelled)" if self.comments_cancelled else "")
        )
        if limits:
            binaryninja.log_warn(
                f"{TITLE}: {self.title}: the results are incomplete, at least {len(self.findings)} simplification(s): "
                + "; ".join(limits)
            )

    def _write_comments(self, analyses: Sequence[Any], ledger: Any) -> int:
        """Comment the findings of each analysis in one undo group; the number of functions done.

        Cancel is polled before each function: the comments already written
        stay, and the ledger that lists them is saved in the same undo group
        (as Remove does), so one Undo or Remove IL Rewrite Comments removes them.
        From :data:`WRITE_PROGRESS_MIN_FUNCTIONS` functions on, the progress
        text names the function being commented.
        """
        total = len(analyses)
        show = total >= WRITE_PROGRESS_MIN_FUNCTIONS
        done = 0
        with self.bv.undoable_transaction():
            for analysis in analyses:
                if self.stopped():
                    break
                if show:
                    self.report_progress(f"{TITLE}: writing comments, function {done + 1} of {total}")
                self.annotated += adapter.annotate_function(analysis.function, analysis.findings, ledger)
                done += 1
            adapter.save_ledger(self.bv, ledger)
        return done


class VerifyTask(BackgroundTaskThread):
    """Re-check every active rule with the equivalence checker and report."""

    def __init__(self, bv: Any, rules: Optional[Sequence[RewriteRule]] = None, title: str = f"{TITLE}: rule verification",
                 report: bool = True, parent: Any = None) -> None:
        super().__init__(f"{TITLE}: verifying rules", parent is None)  # nested: see SimplifyTask
        self.parent = parent
        self.bv = bv
        self.rules = None if rules is None else list(rules)
        self.title = title
        self.report = report
        self.results: List[Tuple[str, str, Dict[int, Any]]] = []
        #: The run was cancelled before every rule was checked.
        self.incomplete = False

    def run(self) -> None:
        try:
            self._run()
        except Exception:  # noqa: BLE001
            _log_exception("rule verification")

    def _run(self) -> None:
        config, _ = read_config(self.bv)
        owner = self.parent or self

        def stopped() -> bool:
            return bool(owner.cancelled)

        def progress(number: int, total: int) -> None:
            owner.progress = _verifying(number, total)

        interrupted = False
        if self.rules is not None:
            rules = list(self.rules)
        else:
            rule_set = CACHE.get(config, should_stop=stopped, progress=progress).rule_set
            rules, interrupted = list(rule_set.rules), rule_set.interrupted
        prover = smt.make_prover(config.smt)
        for index, rule in enumerate(rules):
            if stopped():
                break
            try:
                # Cancelling stops the check of the rule in progress too; that rule is then not reported.
                results = verify_rule_widths(rule, rule.widths or DEFAULT_WIDTHS, config.samples, prover=prover,
                                             should_stop=stopped)
            except VerificationStoppedError:
                break
            self.results.append((rule.name, rule.text, results))
            owner.progress = f"{TITLE}: verified rule {index + 1} of {len(rules)}"
        self.incomplete = interrupted or (stopped() and len(self.results) < len(rules))
        if self.report:
            markdown, plaintext = render_verification(self.title, self.results, cancelled=self.incomplete)
            _report(self.bv, self.title, markdown, plaintext)


class TestRuleTask(BackgroundTaskThread):
    """Verify a single rule and show, in one report, where it would apply. Nothing is changed."""

    def __init__(self, bv: Any, rule: RewriteRule, functions: Optional[Sequence[Any]] = None, scope: str = "") -> None:
        super().__init__(f"{TITLE}: testing rule", True)
        self.bv = bv
        self.rule = rule
        self.functions = None if functions is None else list(functions)
        self.scope = scope
        self.verify: Optional[VerifyTask] = None
        self.simplify: Optional[SimplifyTask] = None

    def run(self) -> None:
        try:
            self.verify = VerifyTask(self.bv, [self.rule], f"{TITLE}: test of {self.rule.name}", report=False,
                                     parent=self)
            try:
                self.verify.run()
            finally:
                self.verify.finish()
            # Constant folding and the soundness guard are off: the report shows exactly where this rule matches,
            # even when it failed verification (the verdict at the top says so).
            engine = RewriteEngine([self.rule], fold_constants=False)
            title = f"{TITLE}: test of {self.rule.name}" + (f" in {self.scope}" if self.scope else "")
            self.simplify = SimplifyTask(self.bv, self.functions, title, engine, annotate=False, report=False,
                                         parent=self)
            try:
                self.simplify.run()
            finally:
                self.simplify.finish()
            config, warnings = read_config(self.bv)
            results = self.verify.results[0][2] if self.verify.results else {}
            context = ReportContext(rules_active=1, notes=tuple(warnings), level=_LEVEL_NAMES.get(config.level, "MLIL"),
                                    report_only=True, comments=False)
            markdown, plaintext = render_test(title, self.rule.text, results, self.simplify.findings,
                                              self.simplify.summary, context)
            LAST_FINDINGS.store(self.bv, title, self.simplify.findings, limit_notes(self.simplify.summary))
            _report(self.bv, title, markdown, plaintext)
        except Exception:  # noqa: BLE001
            _log_exception("rule test")


class CommandTask(BackgroundTaskThread):
    """Runs one command's body off the UI thread; ``result`` is its return value (``None`` after a failure).

    Compiling and verifying rules (Show Active Rules, Export Rules) and
    removing comments at up to every ledger site can take far longer than a
    UI-thread command may.  Prompts and message boxes called from the body are
    dispatched to the UI thread by Binary Ninja.
    """

    def __init__(self, label: str, action: Callable[..., Any], *args: Any) -> None:
        super().__init__(f"{TITLE}: {label}", True)
        self.label = label
        self.action = action
        self.args = args
        self.result: Any = None

    def run(self) -> None:
        try:
            self.result = self.action(*self.args)
        except Exception:  # noqa: BLE001 - a background task must never take the UI down
            _log_exception(self.label)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def _guard(what: str, action: Callable[..., Any]) -> Callable[..., Any]:
    def guarded(*args: Any) -> Any:
        try:
            return action(*args)
        except Exception:  # noqa: BLE001 - commands must never raise into the UI
            _log_exception(what)
            return None

    guarded.__name__ = getattr(action, "__name__", "command")
    guarded.__doc__ = getattr(action, "__doc__", None)
    return guarded


def _valid_view(bv: Any) -> bool:
    return bv is not None


def _valid_function(bv: Any, func: Any) -> bool:
    return bv is not None and func is not None


def cmd_find_function(bv: Any, func: Any) -> SimplifyTask:
    """Report (and annotate) every simplification in this function; the IL is not changed."""
    task = SimplifyTask(bv, [func], f"{TITLE}: {adapter.function_name(func)}")
    task.start()
    return task


def cmd_find_function_hlil(bv: Any, func: Any) -> SimplifyTask:
    """The same on the function's HLIL (the decompiler output)."""
    task = SimplifyTask(bv, [func], f"{TITLE}: {adapter.function_name(func)} (HLIL)", level="hlil")
    task.start()
    return task


def cmd_find_all(bv: Any) -> SimplifyTask:
    task = SimplifyTask(bv, None, f"{TITLE}: all functions")
    task.start()
    return task


def _set_activity(bv: Any, func: Any, enabled: bool) -> bool:
    try:
        return bool(Settings().set_bool(ACTIVITY_NAME, enabled, func, SettingsScope.SettingsResourceScope))
    except Exception:  # noqa: BLE001 - older cores or a missing activity setting
        return False


def _reanalyze_function(func: Any) -> None:
    try:
        func.reanalyze()
    except Exception:  # noqa: BLE001
        binaryninja.log_warn(f"{TITLE}: could not start reanalysis of {adapter.function_name(func)}")


def cmd_rewrite_function(bv: Any, func: Any) -> bool:
    """Enable the MLIL rewrite activity for this function and reanalyze it."""
    name = adapter.function_name(func)
    if not _set_activity(bv, func, True):
        _message(
            f"Could not enable the rewrite activity for {name}. Enable '{ACTIVITY_TITLE}' in the function's "
            f"Function Analysis menu, or set {ACTIVITY_NAME} in Settings, then reanalyze the function.", error=True,
        )
        return False
    _reanalyze_function(func)
    _message(
        f"{name} is being reanalyzed with the active rules rewriting its MLIL (and so its HLIL). Use 'Show IL "
        "Rewrites Applied to Current Function' to see what changed, and 'Restore Original IL of Current Function' "
        "to undo."
    )
    return True


def cmd_restore_function(bv: Any, func: Any) -> bool:
    """Disable the MLIL rewrite activity for this function and reanalyze it."""
    name = adapter.function_name(func)
    if not _set_activity(bv, func, False):
        _message(f"Could not change the rewrite activity setting of {name}; use the function's Function Analysis "
                 f"menu ({ACTIVITY_TITLE}).", error=True)
        return False
    REWRITES.record(bv, adapter.function_start(func), ())
    _reanalyze_function(func)
    _message(f"{name} is being reanalyzed without IL rewriting.")
    return True


def cmd_show_rewrites(bv: Any, func: Any) -> List[Finding]:
    """Report what the rewrite activity changed in this function during this session."""
    name = adapter.function_name(func)
    start = adapter.function_start(func)
    findings = [Finding(name, start, address, before, after, tuple(rules))
                for address, before, after, rules in REWRITES.entries(bv, start)]
    title = f"{TITLE}: IL rewrites in {name}"
    total = REWRITES.total(bv, start)
    # The header counts every recorded rewrite; the table lists the ones the session record kept.
    summary = AnalysisSummary(functions=1, findings=max(total, len(findings)))
    preamble: Tuple[str, ...] = (
        "These expressions were replaced in the MLIL (and so in the HLIL) by the rewrite activity.",)
    if total > len(findings):
        note = (f"{total} rewrite(s) were recorded for {name}; the session record keeps the first "
                f"{len(findings)}, which are listed below.")
        preamble += (note,)
        binaryninja.log_warn(f"{TITLE}: {note}")
    if not findings and REWRITES.dropped(bv, start):
        preamble = (f"The record of the rewrites in {name} was dropped because the session record of IL rewrites "
                    f"holds at most {REWRITES.MAX_FUNCTIONS} functions. Reanalyze the function to record its "
                    "rewrites again.",)
    elif not findings:
        preamble = (f"No rewrites were recorded for {name} in this session. Use 'Rewrite IL of Current Function' "
                    "to enable the activity for it; rewrites made before Binary Ninja was restarted are not listed "
                    "until the function is analysed again.",)
    context = ReportContext(preamble=preamble)
    markdown, plaintext = render_findings(title, findings, summary, context=context)
    _report(bv, title, markdown, plaintext)
    return findings


def cmd_reanalyze(bv: Any) -> bool:
    """Recompile the rules from the current settings and reanalyze the binary.

    Dropping the compiled rules never waits for a compile in progress, so
    the UI thread is not blocked.  When user or file rules have to be
    verified, that runs first in a cancellable background task and the
    binary is reanalyzed when it is done, so the rewrite activity (which
    waits at most :data:`ACTIVITY_COMPILE_SECONDS` for verification) finds
    every rule verified.  Returns whether reanalysis was started, or
    scheduled after that task.
    """
    CACHE.clear()
    config, _ = read_config(bv)
    if config.verify and (config.user_rules or config.rules_file):
        task = CommandTask("Reanalyze with Current Rules", lambda: _reanalyze_when_verified(bv, config, task))
        task.start()
        return True
    return _reanalyze(bv)


def _reanalyze(bv: Any) -> bool:
    try:
        bv.reanalyze()
    except Exception:  # noqa: BLE001
        _message("Could not start reanalysis; use Analysis > Reanalyze All Functions.", error=True)
        return False
    _message("The rules were reloaded from the current settings and every function is being reanalyzed. "
             "Functions with the rewrite activity enabled are rewritten with the new rules.")
    return True


def _reanalyze_when_verified(bv: Any, config: EngineConfig, task: Any = None) -> bool:
    if _compile_in(task, config).rule_set.interrupted:
        _message("Reanalysis was not started because verifying the rules was cancelled. Run 'Reanalyze with "
                 "Current Rules' again to verify them and reanalyze.")
        return False
    return _reanalyze(bv)


def cmd_verify_rules(bv: Any) -> VerifyTask:
    task = VerifyTask(bv)
    task.start()
    return task


def _start(label: str, action: Callable[..., Any], *args: Any) -> CommandTask:
    """Run ``action(*args, task)`` in a new :class:`CommandTask` (``task`` is how it sees a cancellation)."""
    task = CommandTask(label, lambda: action(*args, task))
    task.start()
    return task


def cmd_show_rules(bv: Any) -> CommandTask:
    """Show the active rules; ``result`` is the :class:`CompiledRules` (``None`` when cancelled)."""
    return _start("Show Active Rules", _show_rules, bv)


def _show_rules(bv: Any, task: Any = None) -> Optional[CompiledRules]:
    config, warnings = read_config(bv)
    compiled = _compile_in(task, config)
    if compiled.rule_set.interrupted:
        binaryninja.log_info(f"{TITLE}: Show Active Rules was cancelled while the rules were being verified")
        return None
    title = f"{TITLE}: active rules"
    dropped = compiled.blocked_dropped()
    if dropped:
        binaryninja.log_warn(f"{TITLE}: at least {dropped} more blocked rule use(s) are not listed in the report")
    markdown, plaintext = render_rules(title, compiled.rule_set, compiled.blocked(), dropped)
    notes = list(warnings) + list(compiled.warnings)
    if notes:
        markdown += "\n## Settings\n\n" + "\n".join(f"- {md_text(line)}" for line in notes) + "\n"
        plaintext += "\nSettings:\n" + "\n".join(f"- {line}" for line in notes) + "\n"
    _report(bv, title, markdown, plaintext)
    return compiled


def _text_input(prompt: str) -> Optional[str]:
    value = binaryninja.get_text_line_input(prompt, TITLE)
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _ask_rule() -> Optional[RewriteRule]:
    text = _text_input(TEST_RULE_PROMPT)
    if text is None:
        return None
    try:
        return parse_rule(text, "test")
    except ParseError as exc:
        binaryninja.show_message_box(TITLE, f"Invalid rule: {exc}", MessageBoxButtonSet.OKButtonSet, MessageBoxIcon.ErrorIcon)
        return None


def cmd_test_rule(bv: Any) -> Optional[TestRuleTask]:
    rule = _ask_rule()
    if rule is None:
        return None
    task = TestRuleTask(bv, rule)
    task.start()
    return task


def cmd_test_rule_function(bv: Any, func: Any) -> Optional[TestRuleTask]:
    rule = _ask_rule()
    if rule is None:
        return None
    task = TestRuleTask(bv, rule, [func], adapter.function_name(func))
    task.start()
    return task


def _path(value: Any) -> Optional[str]:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if not isinstance(value, str) or not value.strip():
        return None
    return value


_EXPORT_CHOICES = ("Rules from settings and the rules file", "All active rules, including bundled packs")


def cmd_export_rules(bv: Any) -> CommandTask:
    """Export rules to a rules file; ``result`` is the path written, or ``None``."""
    return _start("Export Rules", _export_rules, bv)


def _export_rules(bv: Any, task: Any = None) -> Optional[str]:
    config, _ = read_config(bv)
    compiled = _compile_in(task, config)
    if compiled.rule_set.interrupted:
        binaryninja.log_info(f"{TITLE}: Export Rules was cancelled while the rules were being verified")
        return None
    entries = compiled.rule_set.entries
    user = compiled.rule_set.user_entries
    choice = 0
    if user and len(user) != len(entries):
        answer = binaryninja.get_choice_input("Rules to export", TITLE, list(_EXPORT_CHOICES))
        if answer is None:
            return None
        choice = 1 if answer == 1 else 0
    elif not user:
        choice = 1
    path = _path(binaryninja.get_save_filename_input("Export rules to", "*.rules", "il-rewrite.rules"))
    if path is None:
        return None
    chosen = entries if choice == 1 else user
    header = f"{TITLE} rules (exported)"
    if choice == 1:
        header += "\nBundled rules are included; when this file is loaded they are skipped while their pack is on."
    text = format_rules([entry.rule for entry in chosen], header=header)
    try:
        write_text_file(path, text)
    except IlRewriteError as exc:
        binaryninja.show_message_box(TITLE, str(exc), MessageBoxButtonSet.OKButtonSet, MessageBoxIcon.ErrorIcon)
        return None
    _message(f"Exported {len(chosen)} rule(s) to {path}. Set 'Rules file' (il_rewrite.rulesFile) to this path to load "
             "them.")
    return path


def cmd_export_findings(bv: Any) -> Optional[CommandTask]:
    """Export the last findings; ``None`` when there are none or no file was chosen.

    The file is chosen here; building the CSV or JSON text (up to
    :data:`MAX_TOTAL_FINDINGS` rows) and writing it run in a
    :class:`CommandTask`, whose ``result`` is the path written, or ``None``.
    """
    last = LAST_FINDINGS.get(bv)
    if last is None:
        _message("There are no findings to export yet. Run a Find Simplifications command first.")
        return None
    title, findings = last
    notes = LAST_FINDINGS.notes(bv)
    path = _path(binaryninja.get_save_filename_input("Export findings to (.csv or .json)", "*.csv",
                                                     "il-rewrite-findings.csv"))
    if path is None:
        return None
    return _start("Export Last Findings", _export_findings, title, findings, notes, path)


def _export_findings(title: str, findings: Sequence[Finding], notes: Sequence[str], path: str,
                     task: Any = None) -> Optional[str]:
    text = findings_json(findings) if path.lower().endswith(".json") else findings_csv(findings)
    if task is not None and task.cancelled:
        binaryninja.log_info(f"{TITLE}: Export Last Findings was cancelled; {path} was not written")
        return None
    try:
        write_text_file(path, text)
    except IlRewriteError as exc:
        binaryninja.show_message_box(TITLE, str(exc), MessageBoxButtonSet.OKButtonSet, MessageBoxIcon.ErrorIcon)
        return None
    message = f"Exported {len(findings)} finding(s) of '{title}' to {path}."
    if notes:
        message += (" The run that found them was incomplete, so there are at least that many: "
                    + "; ".join(notes) + ".")
        binaryninja.log_warn(f"{TITLE}: exported findings of '{title}' are incomplete: " + "; ".join(notes))
    _message(message)
    return path


def cmd_clear_annotations(bv: Any) -> CommandTask:
    """Remove the plugin's comments; ``result`` is the number of addresses changed."""
    task = CommandTask("Remove IL Rewrite Comments", lambda: _clear_annotations(bv, task))
    task.start()
    return task


def _clear_annotations(bv: Any, task: Any = None) -> int:
    """Remove the comments in one undo group, polling ``task`` for cancellation once per function."""
    stopped: List[bool] = []

    def cancelled() -> bool:
        if task is not None and task.cancelled:
            stopped.append(True)
            return True
        return False

    def progress(done: int, total: int) -> None:
        if task is not None:
            task.progress = f"{TITLE}: removing comments, function {done} of {total}"

    with bv.undoable_transaction():
        removed = adapter.clear_annotations(bv, cancelled, progress)
    if stopped:
        _message(f"Removing IL Rewrite comments was cancelled after {removed} address(es). The others are still "
                 "recorded; run the command again to remove them.")
    elif removed:
        _message(f"Removed IL Rewrite comments at {removed} address(es). Your own comment text was kept; "
                 "Undo restores them.")
    else:
        _message("No IL Rewrite comments were found.")
    return removed


COMMANDS: Tuple[Tuple[str, str, str, Callable[..., Any], Callable[..., bool]], ...] = (
    ("function", MENU + "Find Simplifications in Current Function",
     "Report every expression of this function's MLIL that the active rules simplify, and comment it "
     "(the IL itself is not changed).",
     cmd_find_function, _valid_function),
    ("function", MENU + "Find Simplifications in Current Function (HLIL)",
     "Report every expression of this function's HLIL (the decompiler output) that the active rules simplify "
     "(the IL itself is not changed).",
     cmd_find_function_hlil, _valid_function),
    ("view", MENU + "Find Simplifications in All Functions",
     "Report, in a cancellable background task, every expression in every function that the active rules "
     "simplify (the IL itself is not changed).",
     cmd_find_all, _valid_view),
    ("function", MENU + "Rewrite IL of Current Function",
     "Enable the MLIL rewrite activity for this function and reanalyze it, so its MLIL and HLIL show the "
     "simplified expressions.",
     cmd_rewrite_function, _valid_function),
    ("function", MENU + "Restore Original IL of Current Function",
     "Disable the MLIL rewrite activity for this function and reanalyze it.",
     cmd_restore_function, _valid_function),
    ("function", MENU + "Show IL Rewrites Applied to Current Function",
     "List the expressions the rewrite activity replaced in this function, with the rules that fired.",
     cmd_show_rewrites, _valid_function),
    ("view", MENU + "Reanalyze with Current Rules",
     "Reload the rules from the current settings and reanalyze every function (needed after rules change).",
     cmd_reanalyze, _valid_view),
    ("view", MENU + "Verify Active Rules",
     "Check every active rule for equivalence at its widths and report the results with counterexamples.",
     cmd_verify_rules, _valid_view),
    ("view", MENU + "Show Active Rules",
     "List the active rules, the rules that were rejected (with the reason) and blocked uses.",
     cmd_show_rules, _valid_view),
    ("view", MENU + "Test a Rule...",
     "Verify a rule you type and report where it would apply in the whole binary, without changing anything.",
     cmd_test_rule, _valid_view),
    ("function", MENU + "Test a Rule on Current Function...",
     "Verify a rule you type and report where it would apply in this function, without changing anything.",
     cmd_test_rule_function, _valid_function),
    ("view", MENU + "Export Rules...",
     "Write your rules (or all active rules) to a rules file that the Rules file setting can load.",
     cmd_export_rules, _valid_view),
    ("view", MENU + "Export Last Findings...",
     "Save the findings of the last Find Simplifications or Test a Rule report as CSV or JSON.",
     cmd_export_findings, _valid_view),
    ("view", MENU + "Remove IL Rewrite Comments",
     "Remove the '[il-rewrite]' comment lines this plugin wrote (your own comment text is kept).",
     cmd_clear_annotations, _valid_view),
)


# ---------------------------------------------------------------------------
# workflow activity
# ---------------------------------------------------------------------------


def activity_action(context: Any) -> None:
    """Workflow activity: rewrite the function's MLIL with the active rules (re-entrant).

    It runs on an analysis thread, so it waits at most
    :data:`ACTIVITY_COMPILE_SECONDS` for user and file rules to be verified.
    Past that it goes on with the rules verified so far; the others are not
    applied, and a warning says to run Reanalyze with Current Rules, which
    verifies them in a cancellable background task.
    """
    try:
        view = context.view
        config, _ = read_config(view)
        deadline = time.monotonic() + ACTIVITY_COMPILE_SECONDS
        compiled = CACHE.get(config, should_stop=lambda: time.monotonic() >= deadline, accept_partial=True)
        rewriter = adapter.rewrite_mlil(context, compiled.engine, config.max_iterations, config.volatile_loads,
                                        config.forward)
        function = context.function
        changed = REWRITES.record(view, adapter.function_start(function), rewriter.log)
        if rewriter.rewrites and changed:
            name = adapter.function_name(function)
            binaryninja.log_info(
                f"{TITLE}: {rewriter.rewrites} rewrite(s) in {name} "
                "(Show IL Rewrites Applied to Current Function lists them)"
            )
            if len(rewriter.log) > REWRITES.MAX_ENTRIES:
                binaryninja.log_warn(
                    f"{TITLE}: {len(rewriter.log)} rewrite(s) in {name}; the session record keeps only the first "
                    f"{REWRITES.MAX_ENTRIES}"
                )
    except Exception:  # noqa: BLE001 - leave the analysis untouched on any failure
        _log_exception("workflow activity")


def _activity_configuration() -> str:
    return json.dumps({
        "name": ACTIVITY_NAME,
        "title": ACTIVITY_TITLE,
        "description": "Rewrites Medium Level IL with the active IL Rewrite Rules before High Level IL is generated.",
        "eligibility": {"auto": {"default": False}},
    })


def _register_workflow() -> List[str]:
    registered: List[str] = []
    try:
        activity = Activity(_activity_configuration(), action=activity_action)
    except Exception:  # noqa: BLE001 - workflows are optional
        binaryninja.log_warn(f"{TITLE}: workflow API unavailable; the MLIL rewrite activity is not registered")
        return registered
    for name in WORKFLOW_NAMES:
        try:
            if name not in Workflow:
                continue
            workflow = Workflow(name).clone(name)
            workflow.register_activity(activity)
            if not workflow.insert_after(WORKFLOW_ANCHOR, [ACTIVITY_NAME]):
                binaryninja.log_warn(f"{TITLE}: {name} has no {WORKFLOW_ANCHOR} step; activity not added")
                continue
            if workflow.register():
                registered.append(name)
            else:
                binaryninja.log_warn(f"{TITLE}: could not register workflow {name}")
        except Exception:  # noqa: BLE001
            binaryninja.log_warn(f"{TITLE}: could not extend workflow {name}:\n{traceback.format_exc()}")
    return registered


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------


def _register_settings() -> None:
    """Register the ``il_rewrite`` group and its settings (safe to call more than once).

    Each schema carries ``aliases`` with the setting's earlier ``ilRewrite.*`` key, so Binary Ninja
    keeps applying values that were saved under the old names; nothing has to be copied by hand.
    """
    settings = Settings()
    settings.register_group(GROUP, TITLE)
    for key, properties in SETTINGS:
        # Binary Ninja returns False, without raising, for a key that is already registered (a second copy of
        # the plugin, or a reload): only a key that is still missing afterwards is a real failure.
        if not settings.register_setting(key, json.dumps(properties)) and not settings.contains(key):
            binaryninja.log_warn(f"{TITLE}: could not register setting {key}")


def register() -> bool:
    """Register settings, commands and the workflow activity once; later calls return ``False``."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _REGISTERED = True
    _register_settings()
    for kind, name, description, action, is_valid in COMMANDS:
        guarded = _guard(name, action)
        if kind == "function":
            PluginCommand.register_for_function(name, description, guarded, is_valid)
        else:
            PluginCommand.register(name, description, guarded, is_valid)
    _register_workflow()
    return True
