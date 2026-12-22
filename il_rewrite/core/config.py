"""Validated configuration snapshot built from raw setting values.

:func:`normalize_config` accepts whatever the settings store returned
(wrong types, out-of-range numbers, unknown pack names...) and always
produces a usable :class:`EngineConfig`, together with a list of warnings
describing what it had to fix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Tuple

from .limits import MAX_ITERATIONS, MAX_RULES, MAX_TEXT_LENGTH
from .rule_packs import DEFAULT_PACKS, PACK_NAMES

__all__ = ["EngineConfig", "normalize_config", "SAMPLES_RANGE", "ITERATIONS_RANGE", "DEFAULT_SAMPLES", "LEVELS"]

DEFAULT_SAMPLES = 2000
SAMPLES_RANGE = (100, 100_000)
ITERATIONS_RANGE = (1, MAX_ITERATIONS)
_MAX_PATH = 4096
#: IL levels the Find commands can analyse.
LEVELS = ("mlil", "hlil")


@dataclass(frozen=True)
class EngineConfig:
    """Everything that determines which rules run and how."""

    packs: Tuple[str, ...] = DEFAULT_PACKS
    user_rules: Tuple[str, ...] = ()
    rules_file: str = ""
    verify: bool = True
    samples: int = DEFAULT_SAMPLES
    max_iterations: int = 100
    fold_constants: bool = True
    volatile_loads: bool = False
    annotate: bool = True
    forward: bool = True
    level: str = "mlil"
    #: Ask the optional z3 back end (:mod:`il_rewrite.smt`) to prove rule checks, when z3 is installed.
    smt: bool = True

    def rules_key(self) -> tuple:
        """Fields that decide the compiled rule set (used as a cache key)."""
        return (self.packs, self.user_rules, self.rules_file, self.verify, self.samples, self.smt)


def _bool(raw: Mapping[str, Any], key: str, default: bool, warnings: List[str]) -> bool:
    value = raw.get(key, default)
    if isinstance(value, bool):
        return value
    warnings.append(f"{key}: expected true or false, using {str(default).lower()}")
    return default


def _int(raw: Mapping[str, Any], key: str, default: int, bounds: Tuple[int, int], warnings: List[str]) -> int:
    value = raw.get(key, default)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        warnings.append(f"{key}: expected a whole number, using {default}")
        return default
    low, high = bounds
    if value < low or value > high:
        clamped = min(max(value, low), high)
        warnings.append(f"{key}: {value} is outside {low}..{high}, using {clamped}")
        return clamped
    return int(value)


def _strings(raw: Mapping[str, Any], key: str, default: Tuple[str, ...], warnings: List[str]) -> Tuple[str, ...]:
    value = raw.get(key, default)
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        warnings.append(f"{key}: expected a list of strings, using the default")
        return default
    items: List[str] = []
    for item in value:
        if not isinstance(item, str):
            warnings.append(f"{key}: ignoring a non-text entry")
            continue
        items.append(item)
    return tuple(items)


def normalize_config(raw: Any) -> Tuple[EngineConfig, Tuple[str, ...]]:
    """Build an :class:`EngineConfig` from raw values keyed by setting name.

    Recognised keys: ``packs``, ``userRules``, ``rulesFile``,
    ``verifyUserRules``, ``verifySamples``, ``maxIterations``,
    ``foldConstants``, ``volatileLoads``, ``annotate``,
    ``forwardTemporaries``, ``analysisLevel`` and ``smtProof``.
    """
    warnings: List[str] = []
    if not isinstance(raw, Mapping):
        return EngineConfig(), ("settings are unavailable, using defaults",)
    packs: List[str] = []
    for name in _strings(raw, "packs", DEFAULT_PACKS, warnings):
        if name not in PACK_NAMES:
            warnings.append(f"packs: unknown rule pack {name[:64]!r} ignored")
        elif name not in packs:
            packs.append(name)
    rules: List[str] = []
    user_rules = _strings(raw, "userRules", (), warnings)
    for index, text in enumerate(user_rules):
        if not text.strip():
            continue
        if len(rules) >= MAX_RULES:
            ignored = sum(1 for rest in user_rules[index:] if rest.strip())
            warnings.append(f"userRules: more than {MAX_RULES} rules, at least {ignored} rule(s) ignored")
            break
        if len(text) > MAX_TEXT_LENGTH:
            warnings.append(f"userRules: a rule longer than {MAX_TEXT_LENGTH} characters was ignored")
            continue
        rules.append(text)
    path = raw.get("rulesFile", "")
    if not isinstance(path, str):
        warnings.append("rulesFile: expected a path, ignoring it")
        path = ""
    path = path.strip()
    if len(path) > _MAX_PATH or "\x00" in path:
        warnings.append("rulesFile: invalid path, ignoring it")
        path = ""
    level = raw.get("analysisLevel", "mlil")
    if not isinstance(level, str) or level.strip().lower() not in LEVELS:
        warnings.append(f"analysisLevel: expected one of {', '.join(LEVELS)}, using mlil")
        level = "mlil"
    config = EngineConfig(
        packs=tuple(packs),
        user_rules=tuple(rules),
        rules_file=path,
        verify=_bool(raw, "verifyUserRules", True, warnings),
        samples=_int(raw, "verifySamples", DEFAULT_SAMPLES, SAMPLES_RANGE, warnings),
        max_iterations=_int(raw, "maxIterations", 100, ITERATIONS_RANGE, warnings),
        fold_constants=_bool(raw, "foldConstants", True, warnings),
        volatile_loads=_bool(raw, "volatileLoads", False, warnings),
        annotate=_bool(raw, "annotate", True, warnings),
        forward=_bool(raw, "forwardTemporaries", True, warnings),
        level=level.strip().lower(),
        smt=_bool(raw, "smtProof", True, warnings),
    )
    return config, tuple(warnings)
