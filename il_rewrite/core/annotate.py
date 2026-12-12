"""Comment annotations and the ledger that remembers where they were written.

Annotations are whole comment lines that start with :data:`TAG`.  Merging
replaces earlier annotation lines and keeps every other line of an existing
(user) comment untouched; stripping removes only annotation lines.

The :class:`Ledger` lists ``(function start, address)`` pairs that carry
annotations, so they can be removed later.  It is persisted as view metadata
under :data:`METADATA_KEY` (earlier releases used :data:`LEGACY_METADATA_KEY`,
which the adapter still reads and moves); :func:`parse_ledger` accepts
anything (the value comes from a database file) and drops malformed entries
instead of failing.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .errors import ParseError
from .limits import MAX_COMMENT_LENGTH, MAX_LEDGER_SITES

__all__ = [
    "TAG",
    "METADATA_KEY",
    "LEGACY_METADATA_KEY",
    "LEDGER_FORMAT",
    "LEDGER_VERSION",
    "annotation_line",
    "strip_annotations",
    "merge_annotations",
    "has_annotations",
    "Ledger",
    "parse_ledger",
    "ledger_is_newer",
]

TAG = "[il-rewrite]"
#: View metadata key of the ledger (``<package>.state``, versioned by ``format`` and ``version``).
METADATA_KEY = "il_rewrite.state"
#: Where earlier releases stored the same ledger; read, merged and removed when the ledger is next saved.
LEGACY_METADATA_KEY = "il_rewrite.annotations"
LEDGER_FORMAT = "il-rewrite-ledger"
LEDGER_VERSION = 1
_MAX_LINE = 400
_SUMMARY_RESERVE = len(TAG) + 32
_ADDRESS_LIMIT = 1 << 64


def _single_line(text: str) -> str:
    return "".join(char if char.isprintable() else " " for char in text)


def annotation_line(before: str, after: str, rules: Sequence[str] = ()) -> str:
    """``[il-rewrite] before => after (rule, rule)`` on one line of bounded length."""
    text = f"{TAG} {_single_line(str(before))} => {_single_line(str(after))}"
    if rules:
        text += " (" + ", ".join(_single_line(str(rule)) for rule in rules) + ")"
    if len(text) > _MAX_LINE:
        text = text[: _MAX_LINE - 3] + "..."
    return text


def _is_annotation(line: str) -> bool:
    return line.lstrip().startswith(TAG)


def has_annotations(comment: Any) -> bool:
    return isinstance(comment, str) and any(_is_annotation(line) for line in comment.split("\n"))


def strip_annotations(comment: Any) -> str:
    """``comment`` without its annotation lines."""
    if not isinstance(comment, str) or not comment:
        return ""
    kept = [line for line in comment.split("\n") if not _is_annotation(line)]
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


def merge_annotations(comment: Any, lines: Iterable[str]) -> str:
    """``comment`` with its annotation lines replaced by ``lines``.

    The result never exceeds :data:`~.limits.MAX_COMMENT_LENGTH` characters
    unless the user's own text already does; surplus annotation lines are
    summarised.
    """
    base = strip_annotations(comment)
    new = [annotation_line_text(line) for line in lines if line]
    if not new:
        return base
    budget = MAX_COMMENT_LENGTH - len(base)
    kept: List[str] = []
    used = 0
    for index, line in enumerate(new):
        cost = len(line) + 1
        reserve = _SUMMARY_RESERVE if index + 1 < len(new) else 0
        if used + cost + reserve > budget:
            summary = f"{TAG} ... {len(new) - index} more"
            if used + len(summary) + 1 <= budget:
                kept.append(summary)
            break
        kept.append(line)
        used += cost
    if not kept:
        return base
    return f"{base}\n" + "\n".join(kept) if base else "\n".join(kept)


def annotation_line_text(line: str) -> str:
    """Normalise a pre-built annotation line (single line, tagged, bounded)."""
    text = _single_line(str(line))
    if not text.startswith(TAG):
        text = f"{TAG} {text}"
    if len(text) > _MAX_LINE:
        text = text[: _MAX_LINE - 3] + "..."
    return text


def _address(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if not 0 <= value < _ADDRESS_LIMIT:
        return None
    return int(value)


class Ledger:
    """Annotated addresses grouped by function start.

    A ``read_only`` ledger stands for one written by a newer version of the
    plugin (see :func:`ledger_is_newer`): callers must neither store it nor
    remove the comments it would list, so that version's records survive.
    """

    __slots__ = ("_sites", "_count", "read_only")

    def __init__(self, sites: Optional[Mapping[int, Iterable[int]]] = None, read_only: bool = False) -> None:
        self._sites: Dict[int, Set[int]] = {}
        self._count = 0
        self.read_only = bool(read_only)
        if sites:
            for function, addresses in sites.items():
                for address in addresses:
                    self.add(function, address)

    def add(self, function: int, address: int) -> bool:
        """Record an annotation site; ``False`` if invalid or the ledger is full."""
        function_start = _address(function)
        site = _address(address)
        if function_start is None or site is None:
            return False
        bucket = self._sites.setdefault(function_start, set())
        if site in bucket:
            return True
        if self._count >= MAX_LEDGER_SITES:
            if not bucket:
                del self._sites[function_start]
            return False
        bucket.add(site)
        self._count += 1
        return True

    def remove_function(self, function: int) -> Tuple[int, ...]:
        """Forget a function's sites; returns them."""
        removed = tuple(sorted(self._sites.pop(function, ())))
        self._count -= len(removed)
        return removed

    def functions(self) -> Tuple[int, ...]:
        return tuple(sorted(self._sites))

    def addresses(self, function: int) -> Tuple[int, ...]:
        return tuple(sorted(self._sites.get(function, ())))

    def sites(self) -> List[Tuple[int, int]]:
        return [(function, address) for function in sorted(self._sites) for address in sorted(self._sites[function])]

    def __len__(self) -> int:
        return self._count

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Ledger):
            return NotImplemented
        return self.sites() == other.sites()

    def __repr__(self) -> str:
        return f"Ledger({len(self)} sites in {len(self._sites)} functions)"

    def to_metadata(self) -> Dict[str, Any]:
        """A value Binary Ninja metadata can store (dict of str/int/list)."""
        return {
            "format": LEDGER_FORMAT,
            "version": LEDGER_VERSION,
            "sites": [[function, address] for function, address in self.sites()],
        }


def ledger_is_newer(value: Any) -> bool:
    """Whether ``value`` is ledger metadata of a later format version than this plugin writes.

    Such a ledger is not malformed: a newer release of the plugin wrote it.
    It must be left in place rather than overwritten or removed.
    """
    if not isinstance(value, Mapping) or value.get("format") != LEDGER_FORMAT:
        return False
    version = value.get("version")
    return isinstance(version, int) and not isinstance(version, bool) and version > LEDGER_VERSION


def parse_ledger(value: Any, strict: bool = False) -> Tuple[Ledger, int]:
    """Rebuild a ledger from metadata; returns the ledger and the number of dropped entries.

    ``None`` (no metadata) gives an empty ledger.  In lenient mode malformed
    content is dropped and counted; with ``strict=True`` it raises
    :class:`~.errors.ParseError`.
    """
    ledger = Ledger()
    if value is None:
        return ledger, 0

    def reject(message: str) -> Tuple[Ledger, int]:
        if strict:
            raise ParseError(message)
        return ledger, 1

    if not isinstance(value, Mapping):
        return reject("ledger metadata is not a dictionary")
    if value.get("format") != LEDGER_FORMAT:
        return reject("ledger metadata has an unknown format")
    version = value.get("version")
    if isinstance(version, bool) or version != LEDGER_VERSION:
        return reject("ledger metadata has an unsupported version")
    sites = value.get("sites")
    if not isinstance(sites, (list, tuple)):
        return reject("ledger metadata has no site list")
    dropped = 0
    for index, item in enumerate(sites):
        if index >= MAX_LEDGER_SITES:
            dropped += len(sites) - index
            if strict:
                raise ParseError(f"ledger has more than {MAX_LEDGER_SITES} sites")
            break
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not ledger.add(item[0], item[1]):
            if strict:
                raise ParseError(f"invalid ledger entry at index {index}")
            dropped += 1
    return ledger, dropped
