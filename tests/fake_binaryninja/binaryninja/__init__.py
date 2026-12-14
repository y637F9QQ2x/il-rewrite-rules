"""Minimal stand-in for the Binary Ninja Python API, used only by the tests.

Only the names IL Rewrite Rules touches exist here.  Signatures and enum
values follow the Binary Ninja Python API (``tests/test_api_conformance.py``
checks them against a local installation when one is available).  The names,
enumeration values, signatures and operand descriptions repeated here are
those of Binary Ninja's public API (Vector35/binaryninja-api, MIT License,
"Copyright (c) 2015-2026 Vector 35 Inc"; see THIRD-PARTY-NOTICES.md), so that
the plugin sees the same interface; the rest is a simplified stand-in written
for these tests.  State that
tests inspect (registered commands, log lines, reports, prompts, workflow
registrations) is recorded on module-level lists/classes; call
:func:`_reset` between tests.

The Medium Level IL model stores expressions the way the core does (an
operation, a size and operand slots) and materialises instruction objects on
access, so builders (``expr``, ``const``, ``add``...), ``copy_to``,
``translate``, ``finalize`` and ``generate_ssa_form`` behave like the real
ones as far as the plugin can observe.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import json
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

FAKE = True
__version__ = "6.0.0-fake"

# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------

LOG: List[Tuple[str, str, str]] = []


def _log(level: str, text: Any, logger: str = "") -> None:
    LOG.append((level, str(text), logger))


def log_debug(text: Any, logger: str = "") -> None:
    _log("debug", text, logger)


def log_info(text: Any, logger: str = "") -> None:
    _log("info", text, logger)


def log_warn(text: Any, logger: str = "") -> None:
    _log("warn", text, logger)


def log_error(text: Any, logger: str = "") -> None:
    _log("error", text, logger)


# ---------------------------------------------------------------------------
# enums (names and values of Binary Ninja's public API, binaryninja/enums.py; MIT, Vector 35 Inc.)
# ---------------------------------------------------------------------------


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class MediumLevelILOperation(enum.IntEnum):
    MLIL_NOP = 0
    MLIL_SET_VAR = 1
    MLIL_SET_VAR_FIELD = 2
    MLIL_SET_VAR_SPLIT = 3
    MLIL_ASSERT = 4
    MLIL_FORCE_VER = 5
    MLIL_LOAD = 6
    MLIL_LOAD_STRUCT = 7
    MLIL_STORE = 8
    MLIL_STORE_STRUCT = 9
    MLIL_VAR = 10
    MLIL_VAR_FIELD = 11
    MLIL_VAR_SPLIT = 12
    MLIL_ADDRESS_OF = 13
    MLIL_ADDRESS_OF_FIELD = 14
    MLIL_PASS_BY_REF = 15
    MLIL_RETURN_BY_REF = 16
    MLIL_CONST = 17
    MLIL_CONST_DATA = 18
    MLIL_CONST_PTR = 19
    MLIL_EXTERN_PTR = 20
    MLIL_FLOAT_CONST = 21
    MLIL_IMPORT = 22
    MLIL_ADD = 23
    MLIL_ADC = 24
    MLIL_SUB = 25
    MLIL_SBB = 26
    MLIL_AND = 27
    MLIL_OR = 28
    MLIL_XOR = 29
    MLIL_LSL = 30
    MLIL_LSR = 31
    MLIL_ASR = 32
    MLIL_ROL = 33
    MLIL_RLC = 34
    MLIL_ROR = 35
    MLIL_RRC = 36
    MLIL_MUL = 37
    MLIL_MULU_DP = 38
    MLIL_MULS_DP = 39
    MLIL_DIVU = 40
    MLIL_DIVU_DP = 41
    MLIL_DIVS = 42
    MLIL_DIVS_DP = 43
    MLIL_MODU = 44
    MLIL_MODU_DP = 45
    MLIL_MODS = 46
    MLIL_MODS_DP = 47
    MLIL_NEG = 48
    MLIL_NOT = 49
    MLIL_SX = 50
    MLIL_ZX = 51
    MLIL_LOW_PART = 52
    MLIL_JUMP = 53
    MLIL_JUMP_TO = 54
    MLIL_RET_HINT = 55
    MLIL_CALL = 56
    MLIL_CALL_UNTYPED = 57
    MLIL_CALL_PARAM = 58
    MLIL_SEPARATE_PARAM_LIST = 59
    MLIL_SHARED_PARAM_SLOT = 60
    MLIL_VAR_OUTPUT = 61
    MLIL_VAR_OUTPUT_FIELD = 62
    MLIL_STORE_OUTPUT = 63
    MLIL_RET = 64
    MLIL_NORET = 65
    MLIL_IF = 66
    MLIL_GOTO = 67
    MLIL_CMP_E = 68
    MLIL_CMP_NE = 69
    MLIL_CMP_SLT = 70
    MLIL_CMP_ULT = 71
    MLIL_CMP_SLE = 72
    MLIL_CMP_ULE = 73
    MLIL_CMP_SGE = 74
    MLIL_CMP_UGE = 75
    MLIL_CMP_SGT = 76
    MLIL_CMP_UGT = 77
    MLIL_TEST_BIT = 78
    MLIL_BOOL_TO_INT = 79
    MLIL_ADD_OVERFLOW = 80
    MLIL_SYSCALL = 81
    MLIL_SYSCALL_UNTYPED = 82
    MLIL_TAILCALL = 83
    MLIL_TAILCALL_UNTYPED = 84
    MLIL_INTRINSIC = 85
    MLIL_FREE_VAR_SLOT = 86
    MLIL_BP = 87
    MLIL_TRAP = 88
    MLIL_UNDEF = 89
    MLIL_UNIMPL = 90
    MLIL_UNIMPL_MEM = 91
    MLIL_FADD = 92
    MLIL_FSUB = 93
    MLIL_FMUL = 94
    MLIL_FDIV = 95
    MLIL_FSQRT = 96
    MLIL_FNEG = 97
    MLIL_FABS = 98
    MLIL_FLOAT_TO_INT = 99
    MLIL_INT_TO_FLOAT = 100
    MLIL_FLOAT_CONV = 101
    MLIL_ROUND_TO_INT = 102
    MLIL_FLOOR = 103
    MLIL_CEIL = 104
    MLIL_FTRUNC = 105
    MLIL_FCMP_E = 106
    MLIL_FCMP_NE = 107
    MLIL_FCMP_LT = 108
    MLIL_FCMP_LE = 109
    MLIL_FCMP_GE = 110
    MLIL_FCMP_GT = 111
    MLIL_FCMP_O = 112
    MLIL_FCMP_UO = 113
    MLIL_SET_VAR_SSA = 114
    MLIL_SET_VAR_SSA_FIELD = 115
    MLIL_SET_VAR_SPLIT_SSA = 116
    MLIL_SET_VAR_ALIASED = 117
    MLIL_SET_VAR_ALIASED_FIELD = 118
    MLIL_VAR_SSA = 119
    MLIL_VAR_SSA_FIELD = 120
    MLIL_VAR_ALIASED = 121
    MLIL_VAR_ALIASED_FIELD = 122
    MLIL_VAR_SPLIT_SSA = 123
    MLIL_ASSERT_SSA = 124
    MLIL_FORCE_VER_SSA = 125
    MLIL_CALL_SSA = 126
    MLIL_CALL_UNTYPED_SSA = 127
    MLIL_SYSCALL_SSA = 128
    MLIL_SYSCALL_UNTYPED_SSA = 129
    MLIL_TAILCALL_SSA = 130
    MLIL_TAILCALL_UNTYPED_SSA = 131
    MLIL_CALL_PARAM_SSA = 132
    MLIL_CALL_OUTPUT_SSA = 133
    MLIL_VAR_OUTPUT_SSA = 134
    MLIL_VAR_OUTPUT_SSA_FIELD = 135
    MLIL_VAR_OUTPUT_ALIASED = 136
    MLIL_VAR_OUTPUT_ALIASED_FIELD = 137
    MLIL_MEMORY_INTRINSIC_OUTPUT_SSA = 138
    MLIL_LOAD_SSA = 139
    MLIL_LOAD_STRUCT_SSA = 140
    MLIL_STORE_SSA = 141
    MLIL_STORE_STRUCT_SSA = 142
    MLIL_INTRINSIC_SSA = 143
    MLIL_MEMORY_INTRINSIC_SSA = 144
    MLIL_FREE_VAR_SLOT_SSA = 145
    MLIL_VAR_PHI = 146
    MLIL_MEM_PHI = 147
    MLIL_BLOCK_TO_EXPAND = 148
    MLIL_BSWAP = 149
    MLIL_POPCNT = 150
    MLIL_CLZ = 151
    MLIL_CTZ = 152
    MLIL_RBIT = 153
    MLIL_CLS = 154
    MLIL_MINS = 155
    MLIL_MAXS = 156
    MLIL_MINU = 157
    MLIL_MAXU = 158
    MLIL_ABS = 159


class HighLevelILOperation(enum.IntEnum):
    HLIL_NOP = 0
    HLIL_BLOCK = 1
    HLIL_IF = 2
    HLIL_WHILE = 3
    HLIL_DO_WHILE = 4
    HLIL_FOR = 5
    HLIL_SWITCH = 6
    HLIL_CASE = 7
    HLIL_BREAK = 8
    HLIL_CONTINUE = 9
    HLIL_JUMP = 10
    HLIL_RET = 11
    HLIL_NORET = 12
    HLIL_GOTO = 13
    HLIL_LABEL = 14
    HLIL_VAR_DECLARE = 15
    HLIL_VAR_INIT = 16
    HLIL_ASSIGN = 17
    HLIL_ASSIGN_UNPACK = 18
    HLIL_FORCE_VER = 19
    HLIL_ASSERT = 20
    HLIL_VAR = 21
    HLIL_STRUCT_FIELD = 22
    HLIL_ARRAY_INDEX = 23
    HLIL_SPLIT = 24
    HLIL_DEREF = 25
    HLIL_DEREF_FIELD = 26
    HLIL_ADDRESS_OF = 27
    HLIL_PASS_BY_REF = 28
    HLIL_RETURN_BY_REF = 29
    HLIL_CONST = 30
    HLIL_CONST_DATA = 31
    HLIL_CONST_PTR = 32
    HLIL_EXTERN_PTR = 33
    HLIL_FLOAT_CONST = 34
    HLIL_IMPORT = 35
    HLIL_ADD = 36
    HLIL_ADC = 37
    HLIL_SUB = 38
    HLIL_SBB = 39
    HLIL_AND = 40
    HLIL_OR = 41
    HLIL_XOR = 42
    HLIL_LSL = 43
    HLIL_LSR = 44
    HLIL_ASR = 45
    HLIL_ROL = 46
    HLIL_RLC = 47
    HLIL_ROR = 48
    HLIL_RRC = 49
    HLIL_MUL = 50
    HLIL_MULU_DP = 51
    HLIL_MULS_DP = 52
    HLIL_DIVU = 53
    HLIL_DIVU_DP = 54
    HLIL_DIVS = 55
    HLIL_DIVS_DP = 56
    HLIL_MODU = 57
    HLIL_MODU_DP = 58
    HLIL_MODS = 59
    HLIL_MODS_DP = 60
    HLIL_NEG = 61
    HLIL_NOT = 62
    HLIL_SX = 63
    HLIL_ZX = 64
    HLIL_LOW_PART = 65
    HLIL_CALL = 66
    HLIL_CMP_E = 67
    HLIL_CMP_NE = 68
    HLIL_CMP_SLT = 69
    HLIL_CMP_ULT = 70
    HLIL_CMP_SLE = 71
    HLIL_CMP_ULE = 72
    HLIL_CMP_SGE = 73
    HLIL_CMP_UGE = 74
    HLIL_CMP_SGT = 75
    HLIL_CMP_UGT = 76
    HLIL_TEST_BIT = 77
    HLIL_BOOL_TO_INT = 78
    HLIL_ADD_OVERFLOW = 79
    HLIL_SYSCALL = 80
    HLIL_TAILCALL = 81
    HLIL_INTRINSIC = 82
    HLIL_BP = 83
    HLIL_TRAP = 84
    HLIL_UNDEF = 85
    HLIL_UNIMPL = 86
    HLIL_UNIMPL_MEM = 87
    HLIL_STRUCT_INIT = 88
    HLIL_STRUCT_INIT_FIELD = 89
    HLIL_FADD = 90
    HLIL_FSUB = 91
    HLIL_FMUL = 92
    HLIL_FDIV = 93
    HLIL_FSQRT = 94
    HLIL_FNEG = 95
    HLIL_FABS = 96
    HLIL_FLOAT_TO_INT = 97
    HLIL_INT_TO_FLOAT = 98
    HLIL_FLOAT_CONV = 99
    HLIL_ROUND_TO_INT = 100
    HLIL_FLOOR = 101
    HLIL_CEIL = 102
    HLIL_FTRUNC = 103
    HLIL_FCMP_E = 104
    HLIL_FCMP_NE = 105
    HLIL_FCMP_LT = 106
    HLIL_FCMP_LE = 107
    HLIL_FCMP_GE = 108
    HLIL_FCMP_GT = 109
    HLIL_FCMP_O = 110
    HLIL_FCMP_UO = 111
    HLIL_UNREACHABLE = 112
    HLIL_WHILE_SSA = 113
    HLIL_DO_WHILE_SSA = 114
    HLIL_FOR_SSA = 115
    HLIL_VAR_INIT_SSA = 116
    HLIL_ASSIGN_MEM_SSA = 117
    HLIL_ASSIGN_UNPACK_MEM_SSA = 118
    HLIL_FORCE_VER_SSA = 119
    HLIL_ASSERT_SSA = 120
    HLIL_VAR_SSA = 121
    HLIL_VAR_SSA_PARTIAL = 122
    HLIL_ARRAY_INDEX_SSA = 123
    HLIL_DEREF_SSA = 124
    HLIL_DEREF_FIELD_SSA = 125
    HLIL_CALL_SSA = 126
    HLIL_SYSCALL_SSA = 127
    HLIL_INTRINSIC_SSA = 128
    HLIL_VAR_PHI = 129
    HLIL_MEM_PHI = 130
    HLIL_BSWAP = 131
    HLIL_POPCNT = 132
    HLIL_CLZ = 133
    HLIL_CTZ = 134
    HLIL_RBIT = 135
    HLIL_CLS = 136
    HLIL_MINS = 137
    HLIL_MAXS = 138
    HLIL_MINU = 139
    HLIL_MAXU = 140
    HLIL_ABS = 141


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

UI_ENABLED = False


def core_ui_enabled() -> bool:
    return UI_ENABLED


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

_SETTING_TYPES = {"array": list, "boolean": bool, "number": (int, float), "string": str, "object": dict}
_ALLOWED_PROPERTIES = {
    "title", "type", "sorted", "isSerialized", "enum", "enumDescriptions", "minValue", "maxValue",
    "precision", "default", "aliases", "description", "ignore", "message", "readOnly", "optional",
    "hidden", "requiresRestart", "uiSelectionAction",
}
_SCOPES = {"SettingsDefaultScope", "SettingsUserScope", "SettingsProjectScope", "SettingsResourceScope"}


class Settings:
    """Dictionary-backed settings that validate registrations like the core schema."""

    groups: Dict[str, str] = {}
    schema: Dict[str, Dict[str, Any]] = {}
    values: Dict[str, Any] = {}
    resource_values: Dict[Tuple[int, str], Any] = {}
    rejected: List[Tuple[str, str]] = []

    def __init__(self, instance_id: Optional[str] = None, handle: Any = None) -> None:
        self._instance_id = instance_id or "default"

    def register_group(self, group: str, title: str) -> bool:
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if key in Settings.schema:
            # Binary Ninja 6.0 refuses a key that is already registered: False, no exception.
            return False
        try:
            props = json.loads(properties)
        except ValueError:
            Settings.rejected.append((key, "invalid JSON"))
            return False
        problem = self._validate(key, props)
        if problem:
            Settings.rejected.append((key, problem))
            return False
        Settings.schema[key] = props
        return True

    @staticmethod
    def _validate(key: str, props: Any) -> Optional[str]:
        if not isinstance(props, dict):
            return "properties must be an object"
        group = key.split(".", 1)[0]
        if "." not in key or group not in Settings.groups:
            return "unknown group"
        for required in ("title", "type", "description"):
            if not isinstance(props.get(required), str):
                return f"missing {required}"
        if props["type"] not in _SETTING_TYPES:
            return "bad type"
        unknown = set(props) - _ALLOWED_PROPERTIES
        if unknown:
            return f"unknown properties {sorted(unknown)}"
        if "default" in props and props["default"] is not None:
            expected = _SETTING_TYPES[props["type"]]
            default = props["default"]
            if isinstance(default, bool) and props["type"] != "boolean":
                return "default has the wrong type"
            if not isinstance(default, expected):
                return "default has the wrong type"
            if props["type"] == "array" and not all(isinstance(item, str) for item in default):
                return "array defaults must be strings"
            if props["type"] == "array" and "enum" in props and not set(default) <= set(props["enum"]):
                return "array default outside enum"
        for scope in props.get("ignore", []):
            if scope not in _SCOPES:
                return f"bad ignore scope {scope}"
        if props.get("hidden") and "ignore" not in props:
            return "hidden requires ignore"
        aliases = props.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(alias, str) and "." in alias for alias in aliases):
            return "aliases must be an array of setting keys"
        if any(alias in Settings.schema for alias in aliases):
            return "an alias is a registered key"
        return None

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    @staticmethod
    def _names(key: str) -> List[str]:
        """``key`` followed by its deprecated keys (the schema's ``aliases``).

        Like the core, a value saved under a deprecated key (in ``values`` or
        ``resource_values``, which stand for settings.json and the database)
        still applies to the setting that lists it, unless the setting's own
        key has a value in the same scope.
        """
        aliases = Settings.schema.get(key, {}).get("aliases", [])
        return [key] + [alias for alias in aliases if isinstance(alias, str) and alias != key]

    def _get_with_scope(self, key: str, resource: Any = None) -> Tuple[Any, SettingsScope]:
        """The value of ``key`` and the scope it came from, as the core resolves it in auto scope."""
        names = self._names(key)
        if resource is not None:
            for name in names:
                if (id(resource), name) in Settings.resource_values:
                    return (copy.deepcopy(Settings.resource_values[(id(resource), name)]),
                            SettingsScope.SettingsResourceScope)
        for name in names:
            if name in Settings.values:
                return copy.deepcopy(Settings.values[name]), SettingsScope.SettingsUserScope
        if key in Settings.schema:
            return copy.deepcopy(Settings.schema[key].get("default")), SettingsScope.SettingsDefaultScope
        return None, SettingsScope.SettingsInvalidScope

    def _get(self, key: str, resource: Any = None) -> Any:
        return self._get_with_scope(key, resource)[0]

    def get_bool(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return bool(self._get(key, resource) or False)

    def get_double(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> float:
        return float(self._get(key, resource) or 0.0)

    def get_integer(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> int:
        return int(self._get(key, resource) or 0)

    def get_integer_with_scope(self, key: str, resource: Any = None,
                               scope: Any = SettingsScope.SettingsAutoScope) -> Tuple[int, SettingsScope]:
        value, found = self._get_with_scope(key, resource)
        return int(value or 0), found

    def get_string(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> str:
        value = self._get(key, resource)
        return "" if value is None else str(value)

    def get_string_list(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> List[str]:
        value = self._get(key, resource)
        return list(value) if isinstance(value, list) else []

    def _set(self, key: str, value: Any, resource: Any = None) -> bool:
        if key not in Settings.schema:
            return False
        if resource is not None:
            Settings.resource_values[(id(resource), key)] = value
        else:
            Settings.values[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource)

    def set_integer(self, key: str, value: int, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource)

    def set_string(self, key: str, value: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource)

    def set_string_list(self, key: str, value: List[str], resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, list(value), resource)

    @classmethod
    def _reset(cls) -> None:
        cls.groups = {}
        cls.schema = {}
        cls.values = {}
        cls.resource_values = {}
        cls.rejected = []


# ---------------------------------------------------------------------------
# plugin commands and background tasks
# ---------------------------------------------------------------------------


class RegisteredCommand:
    def __init__(self, kind: str, name: str, description: str, action: Callable[..., Any], is_valid: Any) -> None:
        self.kind = kind
        self.name = name
        self.description = description
        self.action = action
        self.is_valid = is_valid


class PluginCommand:
    registered: List[RegisteredCommand] = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable[..., Any], is_valid: Any) -> None:
        if not callable(action) or (is_valid is not None and not callable(is_valid)):
            raise TypeError("action and is_valid must be callable")
        cls.registered.append(RegisteredCommand(kind, name, description, action, is_valid))

    @classmethod
    def register(cls, name: str, description: str, action: Callable[..., Any], is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable[..., Any], is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable[..., Any], is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> RegisteredCommand:
        for command in cls.registered:
            if command.name == name:
                return command
        raise KeyError(name)

    @classmethod
    def _reset(cls) -> None:
        cls.registered = []


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self._progress = initial_progress_text
        self._can_cancel = can_cancel
        self._cancelled = False
        self._finished = False
        self.progress_history: List[str] = []

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)
        self.progress_history.append(self._progress)
        limit = BackgroundTaskThread.auto_cancel_after
        if limit is not None and len(self.progress_history) >= limit:
            self._cancelled = True

    @property
    def can_cancel(self) -> bool:
        return self._can_cancel

    @property
    def finished(self) -> bool:
        return self._finished

    def finish(self) -> None:
        self._finished = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """Runs ``run()`` synchronously inside ``start()``."""

    started: List["BackgroundTaskThread"] = []
    auto_cancel_after: Optional[int] = None

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


# ---------------------------------------------------------------------------
# interaction (scripted answers)
# ---------------------------------------------------------------------------

RESPONSES: Dict[str, List[Any]] = {}
PROMPTS: List[Tuple[str, str]] = []
MESSAGES: List[Tuple[str, str, Any]] = []
REPORTS: List[Tuple[str, str, str]] = []


def queue_response(kind: str, value: Any) -> None:
    RESPONSES.setdefault(kind, []).append(value)


def _answer(kind: str, prompt: str) -> Any:
    PROMPTS.append((kind, prompt))
    queue = RESPONSES.get(kind)
    return queue.pop(0) if queue else None


def get_text_line_input(prompt: str, title: str) -> Optional[bytes]:
    # The real API returns the raw ``c_char_p`` value, i.e. bytes.
    return _answer("text_line", prompt)


def get_open_filename_input(prompt: str, ext: str = "") -> Optional[str]:
    return _answer("open_filename", prompt)


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Optional[str]:
    return _answer("save_filename", prompt)


def get_choice_input(prompt: str, title: str, choices: List[str]) -> Optional[int]:
    PROMPTS.append(("choice_options", " | ".join(choices)))
    return _answer("choice", prompt)


def show_message_box(title: str, text: str, buttons: Any = MessageBoxButtonSet.OKButtonSet,
                     icon: Any = MessageBoxIcon.InformationIcon) -> Any:
    MESSAGES.append((title, text, icon))
    return MessageBoxButtonResult.OKButton


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((title, contents, plaintext))


# ---------------------------------------------------------------------------
# workflows
# ---------------------------------------------------------------------------


class Activity:
    def __init__(self, configuration: str = "", handle: Any = None, action: Optional[Callable[[Any], None]] = None,
                 eligibility: Optional[Callable[[Any], bool]] = None) -> None:
        self.configuration = configuration
        self.config = json.loads(configuration) if configuration else {}
        self.action = action
        self.eligibility = eligibility

    @property
    def name(self) -> str:
        return str(self.config.get("name", ""))

    def __repr__(self) -> str:
        return f"<Activity: {self.name}>"


_DEFAULT_TOPOLOGY = (
    "core.function.generateLiftedIL",
    "core.function.analyzeAndExpandFlags",
    "core.function.generateMediumLevelIL",
    "core.function.generateHighLevelIL",
)


class _WorkflowMetaclass(type):
    def __contains__(cls, name: object) -> bool:
        return isinstance(name, str) and name in Workflow._registry

    def __iter__(cls) -> Iterator["Workflow"]:
        return iter(list(Workflow._registry.values()))

    def get(cls, name: str, default: Any = None) -> Any:
        return Workflow._registry.get(name, default)


class Workflow(metaclass=_WorkflowMetaclass):
    _registry: Dict[str, "Workflow"] = {}
    registrations: List[str] = []
    fail_register = False

    def __init__(self, name: str = "", handle: Any = None, query_registry: bool = True, object_handle: Any = None) -> None:
        self._name = name
        source = Workflow._registry.get(name) if query_registry else None
        if source is not None:
            self.order: List[str] = list(source.order)
            self.activities: Dict[str, Activity] = dict(source.activities)
        else:
            self.order = list(_DEFAULT_TOPOLOGY)
            self.activities = {}
        self._registered = False

    @property
    def name(self) -> str:
        return self._name

    def clone(self, name: Optional[str] = None, activity: str = "") -> "Workflow":
        twin = Workflow(name if name is not None else self._name, query_registry=False)
        twin.order = list(self.order)
        twin.activities = dict(self.activities)
        return twin

    def register_activity(self, activity: Activity, subactivities: List[str] = []) -> Optional[Activity]:
        if not isinstance(activity, Activity):
            raise TypeError("activity must be an Activity")
        self.activities[activity.name] = activity
        return activity

    def contains(self, activity: str) -> bool:
        return activity in self.order

    def insert(self, activity: str, activities: Union[List[str], str]) -> bool:
        names = [activities] if isinstance(activities, str) else list(activities)
        if activity not in self.order:
            return False
        index = self.order.index(activity)
        self.order[index:index] = names
        return True

    def insert_after(self, activity: str, activities: Union[List[str], str]) -> bool:
        names = [activities] if isinstance(activities, str) else list(activities)
        if activity not in self.order:
            return False
        index = self.order.index(activity) + 1
        self.order[index:index] = names
        return True

    def register(self, configuration: str = "") -> bool:
        if Workflow.fail_register:
            return False
        for name, activity in self.activities.items():
            auto = activity.config.get("eligibility", {}).get("auto")
            if isinstance(auto, dict) and name not in Settings.schema:
                # The core creates a boolean setting named after an activity with "auto" eligibility.
                Settings.schema[name] = {"title": activity.config.get("title", name), "type": "boolean",
                                         "default": bool(auto.get("default", True)), "description": ""}
        Workflow._registry[self._name] = self
        Workflow.registrations.append(self._name)
        self._registered = True
        return True

    @property
    def registered(self) -> bool:
        return self._registered

    def __repr__(self) -> str:
        return f"<Workflow: {self._name}>"

    @classmethod
    def _reset(cls) -> None:
        cls._registry = {}
        cls.registrations = []
        cls.fail_register = False
        for name in ("core.function.metaAnalysis", "core.function.objectiveC"):
            workflow = Workflow(name, query_registry=False)
            workflow._registered = True
            cls._registry[name] = workflow


class AnalysisContext:
    def __init__(self, function: Any = None, mlil: Any = None, view: Any = None, llil: Any = None) -> None:
        self._function = function
        self._mlil = mlil
        self._view = view
        self._llil = llil
        self.mlil_assignments: List[Any] = []

    @property
    def view(self) -> Any:
        if self._view is not None:
            return self._view
        return None if self._function is None else self._function.view

    @property
    def function(self) -> Any:
        return self._function

    @property
    def mlil(self) -> Any:
        return self._mlil

    @mlil.setter
    def mlil(self, value: Any) -> None:
        self.mlil_assignments.append(value)
        self._mlil = value

    @property
    def llil(self) -> Any:
        return self._llil


# ---------------------------------------------------------------------------
# Medium Level IL
# ---------------------------------------------------------------------------

MLIL = MediumLevelILOperation
ExpressionIndex = int
InstructionIndex = int


class ILSourceLocation:
    def __init__(self, address: int, source_operand: int) -> None:
        self.address = address
        self.source_operand = source_operand

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ILSourceLocation) and (self.address, self.source_operand) == (other.address, other.source_operand)

    def __hash__(self) -> int:
        return hash((self.address, self.source_operand))

    def __repr__(self) -> str:
        return f"<ILSourceLocation: {self.address:x}, {self.source_operand}>"

    @classmethod
    def from_instruction(cls, instr: "MediumLevelILInstruction", il_direct: bool = True) -> "ILSourceLocation":
        return cls(instr.address, instr.source_operand)


class _Type:
    def __init__(self, width: int) -> None:
        self.width = width


class Variable:
    _next_identifier = 1

    def __init__(self, name: str, identifier: Optional[int] = None, width: Optional[int] = None) -> None:
        self._name = name
        if identifier is None:
            identifier = Variable._next_identifier
            Variable._next_identifier += 1
        self._identifier = identifier
        self._type = None if width is None else _Type(width)

    @property
    def type(self) -> Any:
        return self._type

    @property
    def name(self) -> str:
        return self._name

    @property
    def identifier(self) -> int:
        return self._identifier

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Variable) and other._identifier == self._identifier

    def __hash__(self) -> int:
        return hash(("var", self._identifier))

    def __str__(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"<var {self._name}>"


class SSAVariable:
    def __init__(self, var: Variable, version: int) -> None:
        self.var = var
        self.version = version

    @property
    def name(self) -> str:
        return self.var.name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SSAVariable) and (self.var, self.version) == (other.var, other.version)

    def __hash__(self) -> int:
        return hash((self.var, self.version))

    def __repr__(self) -> str:
        return f"<SSAVariable: {self.var} version {self.version}>"


_BINARY_OPS = {
    MLIL.MLIL_ADD: "+", MLIL.MLIL_SUB: "-", MLIL.MLIL_MUL: "*", MLIL.MLIL_AND: "&", MLIL.MLIL_OR: "|",
    MLIL.MLIL_XOR: "^", MLIL.MLIL_LSL: "<<", MLIL.MLIL_LSR: "u>>", MLIL.MLIL_ASR: "s>>",
    MLIL.MLIL_DIVU: "u/", MLIL.MLIL_DIVS: "s/", MLIL.MLIL_MODU: "u%", MLIL.MLIL_MODS: "s%",
    MLIL.MLIL_CMP_E: "==", MLIL.MLIL_CMP_NE: "!=", MLIL.MLIL_CMP_SLT: "s<", MLIL.MLIL_CMP_ULT: "u<",
    MLIL.MLIL_CMP_SLE: "s<=", MLIL.MLIL_CMP_ULE: "u<=", MLIL.MLIL_CMP_SGE: "s>=", MLIL.MLIL_CMP_UGE: "u>=",
    MLIL.MLIL_CMP_SGT: "s>", MLIL.MLIL_CMP_UGT: "u>", MLIL.MLIL_FADD: "f+", MLIL.MLIL_FMUL: "f*",
    MLIL.MLIL_MULU_DP: "mulu.dp", MLIL.MLIL_TEST_BIT: "test_bit",
}
_FUNCTION_BINARY = {
    MLIL.MLIL_ROL: "rol", MLIL.MLIL_ROR: "ror", MLIL.MLIL_MULU_DP: "mulu.dp", MLIL.MLIL_MULS_DP: "muls.dp",
    MLIL.MLIL_DIVU_DP: "divu.dp", MLIL.MLIL_DIVS_DP: "divs.dp", MLIL.MLIL_MODU_DP: "modu.dp",
    MLIL.MLIL_MODS_DP: "mods.dp", MLIL.MLIL_TEST_BIT: "test_bit", MLIL.MLIL_ADD_OVERFLOW: "add_overflow",
}
_CARRY_OPS = {MLIL.MLIL_ADC: "adc", MLIL.MLIL_SBB: "sbb", MLIL.MLIL_RLC: "rlc", MLIL.MLIL_RRC: "rrc"}
_UNARY_OPS = {
    MLIL.MLIL_NEG: "-", MLIL.MLIL_NOT: "~", MLIL.MLIL_SX: "sx", MLIL.MLIL_ZX: "zx", MLIL.MLIL_LOW_PART: "low",
    MLIL.MLIL_FNEG: "fneg", MLIL.MLIL_BOOL_TO_INT: "bool_to_int",
}
_SIZE_SUFFIX = {1: "b", 2: "w", 4: "d", 8: "q", 10: "t", 16: "o"}

# Operand slot kinds per operation: expr, exprs, var, vars, ssa, ssas, int, label.
_LAYOUT: Dict[MediumLevelILOperation, Tuple[str, ...]] = {
    MLIL.MLIL_NOP: (),
    MLIL.MLIL_SET_VAR: ("var", "expr"),
    MLIL.MLIL_SET_VAR_FIELD: ("var", "int", "expr"),
    MLIL.MLIL_LOAD: ("expr",),
    MLIL.MLIL_LOAD_SSA: ("expr", "int"),
    MLIL.MLIL_STORE: ("expr", "expr"),
    MLIL.MLIL_STORE_SSA: ("expr", "int", "int", "expr"),
    MLIL.MLIL_VAR: ("var",),
    MLIL.MLIL_VAR_FIELD: ("var", "int"),
    MLIL.MLIL_VAR_SSA: ("ssa",),
    MLIL.MLIL_VAR_ALIASED: ("ssa",),
    MLIL.MLIL_VAR_SPLIT: ("var", "var"),
    MLIL.MLIL_LOAD_STRUCT: ("expr", "int"),
    MLIL.MLIL_LOAD_STRUCT_SSA: ("expr", "int", "int"),
    MLIL.MLIL_SET_VAR_SSA: ("ssa", "expr"),
    MLIL.MLIL_CALL_SSA: ("ssas", "expr", "exprs", "int"),
    MLIL.MLIL_ADDRESS_OF: ("var",),
    MLIL.MLIL_CONST: ("int",),
    MLIL.MLIL_CONST_PTR: ("int",),
    MLIL.MLIL_FLOAT_CONST: ("int",),
    MLIL.MLIL_IMPORT: ("int",),
    MLIL.MLIL_CALL: ("vars", "expr", "exprs"),
    MLIL.MLIL_RET: ("exprs",),
    MLIL.MLIL_IF: ("expr", "label", "label"),
    MLIL.MLIL_GOTO: ("label",),
    MLIL.MLIL_JUMP: ("expr",),
    MLIL.MLIL_VAR_PHI: ("ssa", "ssas"),
    MLIL.MLIL_UNDEF: (),
    MLIL.MLIL_UNIMPL: (),
    MLIL.MLIL_BP: (),
    MLIL.MLIL_INTRINSIC: ("vars", "int", "exprs"),
}
for _op in list(_BINARY_OPS) + list(_FUNCTION_BINARY):
    _LAYOUT.setdefault(_op, ("expr", "expr"))
for _op in (MLIL.MLIL_ROL, MLIL.MLIL_ROR):
    _LAYOUT.setdefault(_op, ("expr", "expr"))
for _op in _CARRY_OPS:
    _LAYOUT.setdefault(_op, ("expr", "expr", "expr"))
for _op in _UNARY_OPS:
    _LAYOUT.setdefault(_op, ("expr",))


class _Record:
    __slots__ = ("operation", "size", "operands", "address", "source_operand")

    def __init__(self, operation: MediumLevelILOperation, size: int, operands: List[Any], address: int, source_operand: int) -> None:
        self.operation = operation
        self.size = size
        self.operands = operands
        self.address = address
        self.source_operand = source_operand


class MediumLevelILInstruction:
    """One expression of a fake MLIL function (all operations share this class)."""

    def __init__(self, function: "MediumLevelILFunction", expr_index: int, instr_index: Optional[int] = None) -> None:
        self.function = function
        self.expr_index = expr_index
        self._instr_index = instr_index
        self._record = function._exprs[expr_index]

    # -- core fields ------------------------------------------------------------

    @property
    def operation(self) -> MediumLevelILOperation:
        return self._record.operation

    @property
    def size(self) -> int:
        return self._record.size

    @property
    def address(self) -> int:
        return self._record.address

    @property
    def source_operand(self) -> int:
        return self._record.source_operand

    @property
    def source_location(self) -> ILSourceLocation:
        return ILSourceLocation.from_instruction(self)

    @property
    def raw_operands(self) -> List[Any]:
        return list(self._record.operands)

    def _expr(self, slot: int) -> "MediumLevelILInstruction":
        return self.function.get_expr(self._record.operands[slot])

    def _layout(self) -> Tuple[str, ...]:
        return _LAYOUT.get(self.operation, ())

    def _kind(self, slot: int) -> str:
        layout = self._layout()
        return layout[slot] if slot < len(layout) else ""

    # -- operation-specific properties (mirroring the real per-class names) ---------

    def _require(self, *ops: MediumLevelILOperation) -> None:
        if self.operation not in ops:
            raise AttributeError(f"{self.operation.name} has no such operand")

    @property
    def instr_index(self) -> Optional[int]:
        if self._instr_index is not None:
            return self._instr_index
        return self.function._containing_instruction(self.expr_index)

    @property
    def left(self) -> "MediumLevelILInstruction":
        if self._layout() not in (("expr", "expr"), ("expr", "expr", "expr")):
            raise AttributeError("left")
        return self._expr(0)

    @property
    def right(self) -> "MediumLevelILInstruction":
        if self._layout() not in (("expr", "expr"), ("expr", "expr", "expr")):
            raise AttributeError("right")
        return self._expr(1)

    @property
    def carry(self) -> "MediumLevelILInstruction":
        self._require(*_CARRY_OPS)
        return self._expr(2)

    @property
    def high(self) -> Any:
        self._require(MLIL.MLIL_VAR_SPLIT)
        return self._record.operands[0]

    @property
    def low(self) -> Any:
        self._require(MLIL.MLIL_VAR_SPLIT)
        return self._record.operands[1]

    @property
    def src_memory(self) -> int:
        self._require(MLIL.MLIL_LOAD_SSA, MLIL.MLIL_LOAD_STRUCT_SSA, MLIL.MLIL_STORE_SSA)
        if self.operation == MLIL.MLIL_LOAD_STRUCT_SSA:
            return self._record.operands[2]
        if self.operation == MLIL.MLIL_STORE_SSA:
            return self._record.operands[2]
        return self._record.operands[1]

    # -- SSA ---------------------------------------------------------------------------

    @property
    def ssa_form(self) -> "MediumLevelILInstruction":
        function = self.function
        if function._is_ssa:
            return self
        ssa = function.ssa_form
        return ssa.get_expr(function._ssa_map[self.expr_index])

    @property
    def ssa_memory_version(self) -> int:
        function = self.function._non_ssa or self.function
        function.ssa_form  # make sure the SSA bookkeeping exists
        return function._memory_before[self.instr_index]

    def get_ssa_var_version(self, var: Variable) -> int:
        function = self.function._non_ssa or self.function
        function.ssa_form
        return function._versions_before[self.instr_index].get(var, 0)

    @property
    def src(self) -> Any:
        op = self.operation
        layout = self._layout()
        if layout in (("expr",), ("expr", "int")) and op not in (MLIL.MLIL_JUMP,):
            return self._expr(0)
        if op in (MLIL.MLIL_VAR, MLIL.MLIL_ADDRESS_OF, MLIL.MLIL_VAR_FIELD):
            return self._record.operands[0]
        if op in (MLIL.MLIL_VAR_SSA, MLIL.MLIL_VAR_ALIASED):
            return self._record.operands[0]
        if op in (MLIL.MLIL_SET_VAR, MLIL.MLIL_SET_VAR_SSA):
            return self._expr(1)
        if op in (MLIL.MLIL_LOAD_STRUCT, MLIL.MLIL_LOAD_STRUCT_SSA, MLIL.MLIL_LOAD_SSA):
            return self._expr(0)
        if op == MLIL.MLIL_SET_VAR_FIELD:
            return self._expr(2)
        if op == MLIL.MLIL_STORE:
            return self._expr(1)
        if op == MLIL.MLIL_STORE_SSA:
            return self._expr(3)
        if op == MLIL.MLIL_RET:
            return [self.function.get_expr(index) for index in self._record.operands[0]]
        if op == MLIL.MLIL_VAR_PHI:
            return list(self._record.operands[1])
        raise AttributeError("src")

    @property
    def var(self) -> Any:
        self._require(MLIL.MLIL_VAR, MLIL.MLIL_VAR_SSA, MLIL.MLIL_VAR_ALIASED)
        return self._record.operands[0]

    @property
    def dest(self) -> Any:
        op = self.operation
        if op in (MLIL.MLIL_SET_VAR, MLIL.MLIL_SET_VAR_FIELD, MLIL.MLIL_VAR_PHI, MLIL.MLIL_SET_VAR_SSA):
            return self._record.operands[0]
        if op in (MLIL.MLIL_STORE, MLIL.MLIL_STORE_SSA, MLIL.MLIL_JUMP):
            return self._expr(0)
        if op in (MLIL.MLIL_CALL, MLIL.MLIL_CALL_SSA):
            return self._expr(1)
        if op == MLIL.MLIL_GOTO:
            return self._record.operands[0]
        raise AttributeError("dest")

    @property
    def constant(self) -> int:
        self._require(MLIL.MLIL_CONST, MLIL.MLIL_CONST_PTR, MLIL.MLIL_IMPORT)
        value = self._record.operands[0] & ((1 << 64) - 1)
        return (value & ((1 << 63) - 1)) - (value & (1 << 63))

    @property
    def offset(self) -> int:
        self._require(MLIL.MLIL_VAR_FIELD, MLIL.MLIL_SET_VAR_FIELD, MLIL.MLIL_LOAD_STRUCT, MLIL.MLIL_LOAD_STRUCT_SSA)
        return self._record.operands[1]

    @property
    def output(self) -> List[Variable]:
        self._require(MLIL.MLIL_CALL, MLIL.MLIL_INTRINSIC, MLIL.MLIL_CALL_SSA)
        return list(self._record.operands[0])

    @property
    def params(self) -> List["MediumLevelILInstruction"]:
        self._require(MLIL.MLIL_CALL, MLIL.MLIL_INTRINSIC, MLIL.MLIL_CALL_SSA)
        return [self.function.get_expr(index) for index in self._record.operands[2]]

    @property
    def condition(self) -> "MediumLevelILInstruction":
        self._require(MLIL.MLIL_IF)
        return self._expr(0)

    @property
    def detailed_operands(self) -> List[Tuple[str, Any, str]]:
        op = self.operation
        layout = self._layout()
        if layout == ("expr", "expr"):
            return [("left", self.left, "MediumLevelILInstruction"), ("right", self.right, "MediumLevelILInstruction")]
        if op in _CARRY_OPS:
            return [("left", self.left, "MediumLevelILInstruction"), ("right", self.right, "MediumLevelILInstruction"),
                    ("carry", self.carry, "MediumLevelILInstruction")]
        if op == MLIL.MLIL_VAR_SPLIT:
            return [("high", self.high, "Variable"), ("low", self.low, "Variable")]
        if op == MLIL.MLIL_LOAD_STRUCT:
            return [("src", self.src, "MediumLevelILInstruction"), ("offset", self.offset, "int")]
        if op == MLIL.MLIL_LOAD_STRUCT_SSA:
            return [("src", self.src, "MediumLevelILInstruction"), ("offset", self.offset, "int"),
                    ("src_memory", self.src_memory, "int")]
        if op == MLIL.MLIL_SET_VAR_SSA:
            return [("dest", self.dest, "SSAVariable"), ("src", self.src, "MediumLevelILInstruction")]
        if op == MLIL.MLIL_CALL_SSA:
            return [
                ("output", self.output, "List[SSAVariable]"),
                ("dest", self.dest, "MediumLevelILInstruction"),
                ("params", self.params, "List[MediumLevelILInstruction]"),
                ("src_memory", self._record.operands[3], "int"),
            ]
        if op in (MLIL.MLIL_LOAD,) or (layout == ("expr",) and op != MLIL.MLIL_JUMP):
            return [("src", self.src, "MediumLevelILInstruction")]
        if op == MLIL.MLIL_LOAD_SSA:
            return [("src", self.src, "MediumLevelILInstruction"), ("src_memory", self._record.operands[1], "int")]
        if op == MLIL.MLIL_VAR:
            return [("var", self.var, "Variable")]
        if op in (MLIL.MLIL_VAR_SSA, MLIL.MLIL_VAR_ALIASED):
            return [("var", self.var, "SSAVariable")]
        if op == MLIL.MLIL_ADDRESS_OF:
            return [("src", self.src, "Variable")]
        if op == MLIL.MLIL_VAR_FIELD:
            return [("src", self.src, "Variable"), ("offset", self.offset, "int")]
        if op in (MLIL.MLIL_CONST, MLIL.MLIL_CONST_PTR, MLIL.MLIL_IMPORT):
            return [("constant", self.constant, "int")]
        if op == MLIL.MLIL_SET_VAR:
            return [("dest", self.dest, "Variable"), ("src", self.src, "MediumLevelILInstruction")]
        if op == MLIL.MLIL_SET_VAR_FIELD:
            return [("dest", self.dest, "Variable"), ("offset", self.offset, "int"), ("src", self.src, "MediumLevelILInstruction")]
        if op == MLIL.MLIL_STORE:
            return [("dest", self.dest, "MediumLevelILInstruction"), ("src", self.src, "MediumLevelILInstruction")]
        if op == MLIL.MLIL_STORE_SSA:
            return [
                ("dest", self.dest, "MediumLevelILInstruction"),
                ("dest_memory", self._record.operands[1], "int"),
                ("src_memory", self._record.operands[2], "int"),
                ("src", self.src, "MediumLevelILInstruction"),
            ]
        if op == MLIL.MLIL_CALL:
            return [
                ("output", self.output, "List[Variable]"),
                ("dest", self.dest, "MediumLevelILInstruction"),
                ("params", self.params, "List[MediumLevelILInstruction]"),
            ]
        if op == MLIL.MLIL_INTRINSIC:
            return [
                ("output", self.output, "List[Variable]"),
                ("intrinsic", self._record.operands[1], "ILIntrinsic"),
                ("params", self.params, "List[MediumLevelILInstruction]"),
            ]
        if op == MLIL.MLIL_RET:
            return [("src", self.src, "List[MediumLevelILInstruction]")]
        if op == MLIL.MLIL_IF:
            return [
                ("condition", self.condition, "MediumLevelILInstruction"),
                ("true", self._record.operands[1], "InstructionIndex"),
                ("false", self._record.operands[2], "InstructionIndex"),
            ]
        if op == MLIL.MLIL_JUMP:
            return [("dest", self.dest, "MediumLevelILInstruction")]
        if op == MLIL.MLIL_GOTO:
            return [("dest", self.dest, "InstructionIndex")]
        if op == MLIL.MLIL_VAR_PHI:
            return [("dest", self.dest, "SSAVariable"), ("src", self.src, "List[SSAVariable]")]
        return []

    @property
    def operands(self) -> List[Any]:
        return [item[1] for item in self.detailed_operands]

    def traverse(self, cb: Callable[..., Any], *args: Any, **kwargs: Any) -> Iterator[Any]:
        result = cb(self, *args, **kwargs)
        if result is not None:
            yield result
        for _, operand, _ in self.detailed_operands:
            if isinstance(operand, MediumLevelILInstruction):
                yield from operand.traverse(cb, *args, **kwargs)
            elif isinstance(operand, list):
                for item in operand:
                    if isinstance(item, MediumLevelILInstruction):
                        yield from item.traverse(cb, *args, **kwargs)

    def copy_to(self, dest: "MediumLevelILFunction",
                sub_expr_handler: Optional[Callable[["MediumLevelILInstruction"], int]] = None) -> int:
        return self.function.copy_expr_to(self, dest, sub_expr_handler)

    # -- rendering -----------------------------------------------------------------

    def __str__(self) -> str:
        op = self.operation
        operands = self._record.operands
        suffix = _SIZE_SUFFIX.get(self.size, str(self.size))
        if op == MLIL.MLIL_VAR:
            return operands[0].name
        if op in (MLIL.MLIL_VAR_SSA, MLIL.MLIL_VAR_ALIASED):
            return f"{operands[0].var.name}#{operands[0].version}"
        if op in (MLIL.MLIL_CONST, MLIL.MLIL_IMPORT):
            value = self.constant
            return str(value) if -10 < value < 10 else hex(value)
        if op == MLIL.MLIL_CONST_PTR:
            return hex(self.constant)
        if op in _FUNCTION_BINARY:
            return f"{_FUNCTION_BINARY[op]}.{suffix}({self.left}, {self.right})"
        if op in _CARRY_OPS:
            return f"{_CARRY_OPS[op]}.{suffix}({self.left}, {self.right}, {self.carry})"
        if op == MLIL.MLIL_VAR_SPLIT:
            return f"{self.high.name}:{self.low.name}"
        if op in (MLIL.MLIL_LOAD_STRUCT, MLIL.MLIL_LOAD_STRUCT_SSA):
            return f"[{self.src} + {self.offset:#x}].{suffix}"
        if op == MLIL.MLIL_SET_VAR_SSA:
            return f"{self.dest.var.name}#{self.dest.version} = {self.src}"
        if op == MLIL.MLIL_CALL_SSA:
            outputs = ", ".join(f"{item.var.name}#{item.version}" for item in self.output)
            params = ", ".join(str(param) for param in self.params)
            return f"{outputs + ' = ' if outputs else ''}{self.dest}({params})"
        if op in _BINARY_OPS:
            return f"{self._wrap(self.left)} {_BINARY_OPS[op]} {self._wrap(self.right)}"
        if op in (MLIL.MLIL_NEG, MLIL.MLIL_NOT):
            return f"{_UNARY_OPS[op]}{self._wrap(self.src)}"
        if op in _UNARY_OPS:
            return f"{_UNARY_OPS[op]}.{suffix}({self.src})"
        if op == MLIL.MLIL_LOAD or op == MLIL.MLIL_LOAD_SSA:
            return f"[{self.src}].{suffix}"
        if op == MLIL.MLIL_STORE or op == MLIL.MLIL_STORE_SSA:
            return f"[{self.dest}].{suffix} = {self.src}"
        if op == MLIL.MLIL_SET_VAR:
            return f"{self.dest.name} = {self.src}"
        if op == MLIL.MLIL_SET_VAR_FIELD:
            return f"{self.dest.name}:{self.offset}.{suffix} = {self.src}"
        if op == MLIL.MLIL_ADDRESS_OF:
            return f"&{self.src.name}"
        if op == MLIL.MLIL_VAR_FIELD:
            return f"{self.src.name}:{self.offset}.{suffix}"
        if op == MLIL.MLIL_CALL:
            outputs = ", ".join(var.name for var in self.output)
            params = ", ".join(str(param) for param in self.params)
            prefix = f"{outputs} = " if outputs else ""
            return f"{prefix}{self.dest}({params})"
        if op == MLIL.MLIL_INTRINSIC:
            return f"intrinsic_{operands[1]}({', '.join(str(param) for param in self.params)})"
        if op == MLIL.MLIL_RET:
            return "return " + ", ".join(str(item) for item in self.src)
        if op == MLIL.MLIL_IF:
            return f"if ({self.condition}) then {operands[1]} else {operands[2]}"
        if op == MLIL.MLIL_GOTO:
            return f"goto {operands[0]}"
        if op == MLIL.MLIL_JUMP:
            return f"jump({self.dest})"
        if op == MLIL.MLIL_VAR_PHI:
            sources = ", ".join(f"{item.var.name}#{item.version}" for item in operands[1])
            return f"{operands[0].var.name}#{operands[0].version} = phi({sources})"
        if op == MLIL.MLIL_NOP:
            return "nop"
        if op == MLIL.MLIL_UNDEF:
            return "undefined"
        return op.name.lower()

    @staticmethod
    def _wrap(instr: "MediumLevelILInstruction") -> str:
        text = str(instr)
        return f"({text})" if instr.operation in _BINARY_OPS else text

    def __repr__(self) -> str:
        return f"<{self.operation.name}: {self}>"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MediumLevelILInstruction) and other.function is self.function and other.expr_index == self.expr_index

    def __hash__(self) -> int:
        return hash((id(self.function), self.expr_index))


class MediumLevelILBasicBlock:
    def __init__(self, function: "MediumLevelILFunction", start: int, end: int) -> None:
        self.function = function
        self.start = start
        self.end = end
        self.arch = function.arch

    def __iter__(self) -> Iterator[MediumLevelILInstruction]:
        for index in range(self.start, self.end):
            yield self.function[index]

    def __len__(self) -> int:
        return self.end - self.start


class MediumLevelILFunction:
    """Expression store plus instruction list; one basic block once finalized."""

    def __init__(self, arch: Any = None, handle: Any = None, source_func: Any = None, low_level_il: Any = None) -> None:
        self.arch = arch
        self.source_function = source_func
        self.low_level_il = low_level_il
        self._exprs: List[_Record] = []
        self._instructions: List[int] = []
        self.current_address = 0
        self.finalized = False
        self.ssa_generated = False
        self.copied_from: Optional["MediumLevelILFunction"] = None
        self.fail_on: Dict[str, Exception] = {}
        self._is_ssa = False
        self._non_ssa: Optional["MediumLevelILFunction"] = None
        self._ssa: Optional["MediumLevelILFunction"] = None
        self._ssa_key: Optional[Tuple[int, int]] = None
        self._ssa_map: Dict[int, int] = {}
        self._versions_before: List[Dict[Variable, int]] = []
        self._memory_before: List[int] = []
        self._containing: Optional[Dict[int, int]] = None
        self._definitions: Dict[SSAVariable, int] = {}
        self._uses: Dict[SSAVariable, List[int]] = {}

    # -- access ----------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._instructions)

    def __getitem__(self, index: int) -> MediumLevelILInstruction:
        if isinstance(index, MediumLevelILInstruction):
            raise TypeError("use expr_index")
        if not 0 <= index < len(self._instructions):
            raise IndexError(index)
        return MediumLevelILInstruction(self, self._instructions[index], index)

    def __iter__(self) -> Iterator[MediumLevelILBasicBlock]:
        return iter(self.basic_blocks)

    def get_expr(self, index: int) -> MediumLevelILInstruction:
        if not 0 <= index < len(self._exprs):
            raise IndexError(index)
        return MediumLevelILInstruction(self, index, self._instruction_for(index))

    def get_expr_count(self) -> int:
        return len(self._exprs)

    def _instruction_for(self, expr_index: int) -> Optional[int]:
        for instr_index, root in enumerate(self._instructions):
            if root == expr_index:
                return instr_index
        return None

    def _children(self, expr_index: int) -> List[int]:
        record = self._exprs[expr_index]
        found: List[int] = []
        for slot, kind in enumerate(_LAYOUT.get(record.operation, ())):
            if kind == "expr":
                found.append(record.operands[slot])
            elif kind == "exprs":
                found.extend(record.operands[slot])
        return found

    def _containing_instruction(self, expr_index: int) -> Optional[int]:
        if self._containing is None or len(self._containing) < len(self._instructions):
            table: Dict[int, int] = {}
            for instr_index, root in enumerate(self._instructions):
                stack = [root]
                while stack:
                    item = stack.pop()
                    table.setdefault(item, instr_index)
                    stack.extend(self._children(item))
            self._containing = table
        return self._containing.get(expr_index)

    # -- SSA form (straight-line functions: one block, no phis unless a test appends them) --

    @property
    def ssa_form(self) -> Optional["MediumLevelILFunction"]:
        if "ssa_form" in self.fail_on:
            raise self.fail_on["ssa_form"]
        if self._is_ssa:
            return self
        key = (len(self._instructions), len(self._exprs))
        if self._ssa is None or self._ssa_key != key:
            self._build_ssa()
            self._ssa_key = key
        return self._ssa

    @property
    def non_ssa_form(self) -> Optional["MediumLevelILFunction"]:
        return self._non_ssa if self._is_ssa else self

    def _build_ssa(self) -> None:
        ssa = MediumLevelILFunction(self.arch, source_func=self.source_function)
        ssa._is_ssa = True
        ssa._non_ssa = self
        versions: Dict[Variable, int] = {}
        state = {"memory": 0}
        mapping: Dict[int, int] = {}
        self._versions_before = []
        self._memory_before = []

        def location(record: _Record) -> ILSourceLocation:
            return ILSourceLocation(record.address, record.source_operand)

        def translate(index: int) -> int:
            record = self._exprs[index]
            op = record.operation
            if op == MLIL.MLIL_VAR:
                var = record.operands[0]
                new = ssa.expr(MLIL.MLIL_VAR_SSA, SSAVariable(var, versions.get(var, 0)), size=record.size,
                               source_location=location(record))
            elif op == MLIL.MLIL_LOAD:
                new = ssa.expr(MLIL.MLIL_LOAD_SSA, translate(record.operands[0]), state["memory"], size=record.size,
                               source_location=location(record))
            elif op == MLIL.MLIL_LOAD_STRUCT:
                new = ssa.expr(MLIL.MLIL_LOAD_STRUCT_SSA, translate(record.operands[0]), record.operands[1],
                               state["memory"], size=record.size, source_location=location(record))
            else:
                operands: List[Any] = []
                for slot, kind in enumerate(_LAYOUT.get(op, ())):
                    value = record.operands[slot]
                    if kind == "expr":
                        operands.append(translate(value))
                    elif kind == "exprs":
                        operands.append([translate(item) for item in value])
                    else:
                        operands.append(copy.copy(value) if isinstance(value, list) else value)
                operands += [0] * (5 - len(operands))
                new = ssa.expr(op, *operands[:5], size=record.size, source_location=location(record))
            mapping[index] = new
            return new

        for root in self._instructions:
            self._versions_before.append(dict(versions))
            self._memory_before.append(state["memory"])
            record = self._exprs[root]
            op = record.operation
            if op == MLIL.MLIL_SET_VAR:
                var = record.operands[0]
                source = translate(record.operands[1])
                versions[var] = versions.get(var, 0) + 1
                new = ssa.expr(MLIL.MLIL_SET_VAR_SSA, SSAVariable(var, versions[var]), source, size=record.size,
                               source_location=location(record))
            elif op == MLIL.MLIL_STORE:
                dest = translate(record.operands[0])
                source = translate(record.operands[1])
                new = ssa.expr(MLIL.MLIL_STORE_SSA, dest, state["memory"] + 1, state["memory"], source,
                               size=record.size, source_location=location(record))
                state["memory"] += 1
            elif op == MLIL.MLIL_CALL:
                dest = translate(record.operands[1])
                params = [translate(item) for item in record.operands[2]]
                state["memory"] += 1
                outputs = []
                for var in record.operands[0]:
                    versions[var] = versions.get(var, 0) + 1
                    outputs.append(SSAVariable(var, versions[var]))
                new = ssa.expr(MLIL.MLIL_CALL_SSA, outputs, dest, params, state["memory"],
                               source_location=location(record))
            else:
                new = translate(root)
            mapping[root] = new
            ssa.append(new)
        self._ssa_map = mapping
        self._ssa = ssa
        ssa._index_ssa()

    def _index_ssa(self) -> None:
        self._definitions = {}
        self._uses = {}
        for instr_index, root in enumerate(self._instructions):
            record = self._exprs[root]
            if record.operation in (MLIL.MLIL_SET_VAR_SSA, MLIL.MLIL_VAR_PHI):
                self._definitions[record.operands[0]] = instr_index
            if record.operation == MLIL.MLIL_CALL_SSA:
                for output in record.operands[0]:
                    self._definitions[output] = instr_index
            reads: List[SSAVariable] = []
            if record.operation == MLIL.MLIL_VAR_PHI:
                reads.extend(record.operands[1])
            stack = list(self._children(root))
            while stack:
                item = stack.pop()
                child = self._exprs[item]
                if child.operation in (MLIL.MLIL_VAR_SSA, MLIL.MLIL_VAR_ALIASED):
                    reads.append(child.operands[0])
                stack.extend(self._children(item))
            for read in reads:
                uses = self._uses.setdefault(read, [])
                if instr_index not in uses:
                    uses.append(instr_index)

    def get_ssa_var_definition(self, ssa_var: SSAVariable) -> Optional[MediumLevelILInstruction]:
        if "get_ssa_var_definition" in self.fail_on:
            raise self.fail_on["get_ssa_var_definition"]
        if not self._is_ssa:
            raise ValueError("not an SSA function")
        if len(self._definitions) == 0 or any(index >= len(self._instructions) for index in self._definitions.values()):
            self._index_ssa()
        index = self._definitions.get(ssa_var)
        return None if index is None else self[index]

    def get_ssa_var_uses(self, ssa_var: SSAVariable) -> List[MediumLevelILInstruction]:
        if not self._is_ssa:
            raise ValueError("not an SSA function")
        return [self[index] for index in self._uses.get(ssa_var, [])]

    @property
    def basic_blocks(self) -> List[MediumLevelILBasicBlock]:
        if "basic_blocks" in self.fail_on:
            raise self.fail_on["basic_blocks"]
        return [MediumLevelILBasicBlock(self, 0, len(self._instructions))] if self._instructions else []

    @property
    def instructions(self) -> Iterator[MediumLevelILInstruction]:
        for block in self.basic_blocks:
            yield from block

    @property
    def view(self) -> Any:
        return None if self.source_function is None else self.source_function.view

    # -- building ---------------------------------------------------------------

    def set_current_address(self, value: int, arch: Any = None) -> None:
        self.current_address = value

    def expr(self, operation: MediumLevelILOperation, a: int = 0, b: int = 0, c: int = 0, d: int = 0, e: int = 0,
             size: int = 0, source_location: Optional[ILSourceLocation] = None) -> int:
        if "expr" in self.fail_on:
            raise self.fail_on["expr"]
        if isinstance(operation, str):
            operation = MediumLevelILOperation[operation]
        operation = MediumLevelILOperation(operation)
        layout = _LAYOUT.get(operation, ())
        operands = [a, b, c, d, e][: max(len(layout), 1)] if layout else []
        for slot, kind in enumerate(layout):
            if kind == "expr" and not (isinstance(operands[slot], int) and 0 <= operands[slot] < len(self._exprs)):
                raise ValueError(f"{operation.name}: operand {slot} is not an expression of this function")
            if kind == "exprs" and not all(isinstance(i, int) and 0 <= i < len(self._exprs) for i in operands[slot]):
                raise ValueError(f"{operation.name}: operand {slot} lists foreign expressions")
        address = source_location.address if source_location is not None else self.current_address
        source_operand = source_location.source_operand if source_location is not None else 0xFFFFFFFF
        self._exprs.append(_Record(operation, size, operands, address, source_operand))
        return len(self._exprs) - 1

    def append(self, expr: int, source_location: Optional[ILSourceLocation] = None) -> int:
        if not 0 <= expr < len(self._exprs):
            raise ValueError("append: not an expression of this function")
        self._instructions.append(expr)
        if self._is_ssa:
            self._index_ssa()
        return len(self._instructions) - 1

    def nop(self, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_NOP, source_location=loc)

    def const(self, size: int, value: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_CONST, value, size=size, source_location=loc)

    def const_pointer(self, size: int, value: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_CONST_PTR, value, size=size, source_location=loc)

    def var(self, size: int, src: Variable, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_VAR, src, size=size, source_location=loc)

    def var_ssa(self, size: int, src: SSAVariable, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_VAR_SSA, src, size=size, source_location=loc)

    def var_field(self, size: int, src: Variable, offset: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_VAR_FIELD, src, offset, size=size, source_location=loc)

    def var_split(self, size: int, hi: Variable, lo: Variable, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_VAR_SPLIT, hi, lo, size=size, source_location=loc)

    def address_of(self, var: Variable, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_ADDRESS_OF, var, source_location=loc)

    def undefined(self, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_UNDEF, source_location=loc)

    def binary(self, operation: MediumLevelILOperation, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(operation, a, b, size=size, source_location=loc)

    def add(self, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_ADD, a, b, size=size, source_location=loc)

    def sub(self, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_SUB, a, b, size=size, source_location=loc)

    def mult(self, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_MUL, a, b, size=size, source_location=loc)

    def and_expr(self, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_AND, a, b, size=size, source_location=loc)

    def or_expr(self, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_OR, a, b, size=size, source_location=loc)

    def xor_expr(self, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_XOR, a, b, size=size, source_location=loc)

    def neg_expr(self, size: int, value: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_NEG, value, size=size, source_location=loc)

    def not_expr(self, size: int, value: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_NOT, value, size=size, source_location=loc)

    def compare_equal(self, size: int, a: int, b: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_CMP_E, a, b, size=size, source_location=loc)

    def load(self, size: int, src: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_LOAD, src, size=size, source_location=loc)

    def store(self, size: int, dest: int, src: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_STORE, dest, src, size=size, source_location=loc)

    def set_var(self, size: int, dest: Variable, src: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_SET_VAR, dest, src, size=size, source_location=loc)

    def call(self, output: List[Variable], dest: int, params: List[int], loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_CALL, list(output), dest, list(params), source_location=loc)

    def ret(self, sources: List[int], loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_RET, list(sources), source_location=loc)

    def if_expr(self, operand: int, t: int, f: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_IF, operand, t, f, source_location=loc)

    def goto(self, label: int, loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_GOTO, label, source_location=loc)

    def var_phi(self, dest: SSAVariable, sources: List[SSAVariable], loc: Optional[ILSourceLocation] = None) -> int:
        return self.expr(MLIL.MLIL_VAR_PHI, dest, list(sources), source_location=loc)

    # -- copying -----------------------------------------------------------------

    def copy_expr_to(self, expr: MediumLevelILInstruction, dest: "MediumLevelILFunction",
                     sub_expr_handler: Optional[Callable[[MediumLevelILInstruction], int]] = None) -> int:
        if sub_expr_handler is None:
            def sub_expr_handler(sub: MediumLevelILInstruction) -> int:
                return self.copy_expr_to(sub, dest)
        record = expr._record
        layout = _LAYOUT.get(record.operation)
        if layout is None:
            raise NotImplementedError(f"unknown expr operation {record.operation} in copy_expr_to")
        operands: List[Any] = []
        for slot, kind in enumerate(layout):
            value = record.operands[slot]
            if kind == "expr":
                operands.append(sub_expr_handler(self.get_expr(value)))
            elif kind == "exprs":
                operands.append([sub_expr_handler(self.get_expr(index)) for index in value])
            else:
                operands.append(copy.copy(value) if isinstance(value, list) else value)
        while len(operands) < 5:
            operands.append(0)
        return dest.expr(record.operation, *operands[:5], size=record.size, source_location=expr.source_location)

    def prepare_to_copy_function(self, src: "MediumLevelILFunction") -> None:
        self.copied_from = src

    def prepare_to_copy_block(self, src: MediumLevelILBasicBlock) -> None:
        pass

    def translate(self, expr_handler: Callable[["MediumLevelILFunction", MediumLevelILBasicBlock, MediumLevelILInstruction], int]) -> "MediumLevelILFunction":
        propagated = MediumLevelILFunction(self.arch, source_func=self.source_function, low_level_il=self.low_level_il)
        propagated.prepare_to_copy_function(self)
        for block in self.basic_blocks:
            propagated.prepare_to_copy_block(block)
            for instr_index in range(block.start, block.end):
                instr = self[instr_index]
                propagated.set_current_address(instr.address, block.arch)
                propagated.append(expr_handler(propagated, block, instr), ILSourceLocation.from_instruction(instr))
        return propagated

    def finalize(self) -> None:
        if "finalize" in self.fail_on:
            raise self.fail_on["finalize"]
        self.finalized = True

    def generate_ssa_form(self, analyze_conditionals: bool = True, handle_aliases: bool = True,
                          known_not_aliases: Optional[List[Any]] = None, known_aliases: Optional[List[Any]] = None) -> None:
        self.ssa_generated = True

    def text(self) -> List[str]:
        """Rendering of every instruction (test helper)."""
        return [str(instr) for instr in self.instructions]


# ---------------------------------------------------------------------------
# High Level IL (a tree of named operands; enough for the plugin's read-only walk)
# ---------------------------------------------------------------------------

HLIL = HighLevelILOperation
_BINARY_NAMES = ("left", "right")
_HLAYOUT: Dict[HighLevelILOperation, Tuple[Tuple[str, str], ...]] = {
    HLIL.HLIL_NOP: (),
    HLIL.HLIL_BLOCK: (("body", "exprs"),),
    HLIL.HLIL_IF: (("condition", "expr"), ("true", "expr"), ("false", "expr")),
    HLIL.HLIL_WHILE: (("condition", "expr"), ("body", "expr")),
    HLIL.HLIL_RET: (("src", "exprs"),),
    HLIL.HLIL_ASSIGN: (("dest", "expr"), ("src", "expr")),
    HLIL.HLIL_VAR_INIT: (("dest", "var"), ("src", "expr")),
    HLIL.HLIL_VAR: (("var", "var"),),
    HLIL.HLIL_VAR_SSA: (("var", "ssa"),),
    HLIL.HLIL_CONST: (("constant", "int"),),
    HLIL.HLIL_CONST_PTR: (("constant", "int"),),
    HLIL.HLIL_DEREF: (("src", "expr"),),
    HLIL.HLIL_CALL: (("dest", "expr"), ("params", "exprs")),
    HLIL.HLIL_SPLIT: (("high", "expr"), ("low", "expr")),
    HLIL.HLIL_STRUCT_FIELD: (("src", "expr"), ("offset", "int"), ("member_index", "int")),
    HLIL.HLIL_DEREF_FIELD: (("src", "expr"), ("offset", "int"), ("member_index", "int")),
    HLIL.HLIL_ARRAY_INDEX: (("src", "expr"), ("index", "expr")),
    HLIL.HLIL_UNDEF: (),
    HLIL.HLIL_FADD: (("left", "expr"), ("right", "expr")),
}
for _name in ("ADD", "SUB", "MUL", "DIVU", "DIVS", "MODU", "MODS", "AND", "OR", "XOR", "LSL", "LSR", "ASR", "ROL",
              "ROR", "CMP_E", "CMP_NE", "CMP_SLT", "CMP_ULT", "CMP_SLE", "CMP_ULE", "CMP_SGE", "CMP_UGE", "CMP_SGT",
              "CMP_UGT", "TEST_BIT", "ADD_OVERFLOW", "MULU_DP", "MULS_DP", "DIVU_DP", "DIVS_DP", "MODU_DP", "MODS_DP"):
    _HLAYOUT[HLIL[f"HLIL_{_name}"]] = (("left", "expr"), ("right", "expr"))
for _name in ("NEG", "NOT", "SX", "ZX", "LOW_PART", "BOOL_TO_INT"):
    _HLAYOUT[HLIL[f"HLIL_{_name}"]] = (("src", "expr"),)
for _name in ("ADC", "SBB", "RLC", "RRC"):
    _HLAYOUT[HLIL[f"HLIL_{_name}"]] = (("left", "expr"), ("right", "expr"), ("carry", "expr"))
_HSYMBOLS = {
    HLIL.HLIL_ADD: "+", HLIL.HLIL_SUB: "-", HLIL.HLIL_MUL: "*", HLIL.HLIL_AND: "&", HLIL.HLIL_OR: "|",
    HLIL.HLIL_XOR: "^", HLIL.HLIL_LSL: "<<", HLIL.HLIL_LSR: "u>>", HLIL.HLIL_ASR: "s>>", HLIL.HLIL_CMP_E: "==",
    HLIL.HLIL_CMP_NE: "!=", HLIL.HLIL_CMP_SLT: "s<", HLIL.HLIL_CMP_ULT: "u<", HLIL.HLIL_FADD: "f+",
}


class HighLevelILInstruction:
    def __init__(self, function: "HighLevelILFunction", expr_index: int) -> None:
        self.function = function
        self.expr_index = expr_index
        self._record = function._exprs[expr_index]

    @property
    def operation(self) -> HighLevelILOperation:
        return self._record.operation

    @property
    def size(self) -> int:
        return self._record.size

    @property
    def address(self) -> int:
        return self._record.address

    def _value(self, slot: int) -> Any:
        _, kind = _HLAYOUT[self.operation][slot]
        value = self._record.operands[slot]
        if kind == "expr":
            return HighLevelILInstruction(self.function, value)
        if kind == "exprs":
            return [HighLevelILInstruction(self.function, item) for item in value]
        return value

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        for slot, (operand, _) in enumerate(_HLAYOUT.get(self._record.operation, ())):
            if operand == name:
                return self._value(slot)
        raise AttributeError(f"{self._record.operation.name} has no operand {name}")

    @property
    def detailed_operands(self) -> List[Tuple[str, Any, str]]:
        layout = _HLAYOUT.get(self.operation, ())
        return [(name, self._value(slot), kind) for slot, (name, kind) in enumerate(layout)]

    def __str__(self) -> str:
        op = self.operation
        if op == HLIL.HLIL_VAR:
            return self.var.name
        if op == HLIL.HLIL_VAR_SSA:
            return f"{self.var.var.name}#{self.var.version}"
        if op in (HLIL.HLIL_CONST, HLIL.HLIL_CONST_PTR):
            return hex(self.constant) if self.constant > 9 else str(self.constant)
        if op in _HSYMBOLS:
            return f"({self.left} {_HSYMBOLS[op]} {self.right})"
        if op == HLIL.HLIL_DEREF:
            return f"*({self.src})"
        if op == HLIL.HLIL_STRUCT_FIELD:
            return f"{self.src}.field_{self.offset:x}"
        if op == HLIL.HLIL_DEREF_FIELD:
            return f"{self.src}->field_{self.offset:x}"
        if op == HLIL.HLIL_ARRAY_INDEX:
            return f"{self.src}[{self.index}]"
        if op == HLIL.HLIL_UNDEF:
            return "undefined"
        return op.name.lower()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, HighLevelILInstruction) and other.function is self.function and other.expr_index == self.expr_index

    def __hash__(self) -> int:
        return hash((id(self.function), self.expr_index))


class HighLevelILFunction:
    def __init__(self, arch: Any = None, handle: Any = None, source_func: Any = None) -> None:
        self.arch = arch
        self.source_function = source_func
        self._exprs: List[_Record] = []
        self._root: Optional[int] = None
        self.current_address = 0

    def expr(self, operation: HighLevelILOperation, *operands: Any, size: int = 0) -> int:
        layout = _HLAYOUT.get(HighLevelILOperation(operation))
        if layout is None or len(operands) != len(layout):
            raise ValueError(f"{operation!r}: expected {len(layout or ())} operand(s)")
        self._exprs.append(_Record(HighLevelILOperation(operation), size, list(operands), self.current_address, 0))
        return len(self._exprs) - 1

    @property
    def root(self) -> Optional[HighLevelILInstruction]:
        return None if self._root is None else HighLevelILInstruction(self, self._root)

    @root.setter
    def root(self, value: Any) -> None:
        self._root = value.expr_index if isinstance(value, HighLevelILInstruction) else int(value)

    def get_expr(self, index: int) -> HighLevelILInstruction:
        return HighLevelILInstruction(self, index)


# ---------------------------------------------------------------------------
# symbols, functions, binary views
# ---------------------------------------------------------------------------


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, address: int, name: str, raw_name: Optional[str] = None) -> None:
        self._type = sym_type
        self._address = address
        self._name = name
        self._raw_name = raw_name if raw_name is not None else name

    @property
    def type(self) -> SymbolType:
        return self._type

    @property
    def name(self) -> str:
        return self._name

    @property
    def raw_name(self) -> str:
        return self._raw_name

    @property
    def address(self) -> int:
        return self._address


Symbol = CoreSymbol


class FileMetadata:
    _next_session = 1

    def __init__(self, filename: str = "sample.bin") -> None:
        self.filename = filename
        self.session_id = FileMetadata._next_session
        FileMetadata._next_session += 1


class Segment:
    def __init__(self, start: int, length: int, readable: bool = True, writable: bool = False, executable: bool = False) -> None:
        self.start = start
        self.length = length
        self.end = start + length
        self.readable = readable
        self.writable = writable
        self.executable = executable


class Section:
    def __init__(self, name: str, start: int, length: int) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.end = start + length


class CoreArchitecture:
    def __init__(self, name: str = "x86_64", endianness: Endianness = Endianness.LittleEndian, address_size: int = 8) -> None:
        self.name = name
        self.endianness = endianness
        self.address_size = address_size


Architecture = CoreArchitecture


class Function:
    def __init__(self, view: "BinaryView", start: int, name: str, mlil: Any = None, hlil: Any = None,
                 arch: Any = None) -> None:
        self._view = view
        self._start = start
        self._name = name
        self._mlil = mlil
        self._hlil = hlil
        self._arch = arch
        self.comments: Dict[int, str] = {}
        self.reanalyzed = 0
        if isinstance(mlil, MediumLevelILFunction):
            mlil.source_function = self

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def name(self) -> str:
        return self._name

    @property
    def arch(self) -> Any:
        return self._arch

    @property
    def mlil(self) -> Any:
        if isinstance(self._mlil, Exception):
            raise self._mlil
        return self._mlil

    @property
    def hlil(self) -> Any:
        if isinstance(self._hlil, Exception):
            raise self._hlil
        return self._hlil

    def reanalyze(self, update_type: Any = None) -> None:
        if isinstance(self._mlil, Exception) and str(self._mlil) == "reanalyze":
            raise self._mlil
        self.reanalyzed += 1

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if not isinstance(comment, str):
            raise TypeError("comment must be a string")
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)

    def __repr__(self) -> str:
        return f"<func: {self._name}@{self._start:#x}>"


class BinaryView:
    """``bytearray``-backed view (the spec's FakeBinaryView)."""

    def __init__(self, data: bytes = b"", start: int = 0, filename: str = "sample.bin",
                 segments: Optional[List[Segment]] = None, sections: Optional[List[Section]] = None) -> None:
        self._data = bytearray(data)
        self._start = start
        self.file = FileMetadata(filename)
        self._segments = segments if segments is not None else ([Segment(start, len(data))] if data else [])
        self._sections = sections or []
        self._functions: List[Function] = []
        self._symbols: List[CoreSymbol] = []
        self.comments: Dict[int, str] = {}
        self.metadata: Dict[str, Any] = {}
        self.transactions = 0
        self.rolled_back = 0
        self.reports: List[Tuple[str, str, str]] = []
        self.arch = None
        self.address_size = 8
        self.reanalyzed = 0

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def length(self) -> int:
        return len(self._data)

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    @property
    def sections(self) -> Dict[str, Section]:
        return {section.name: section for section in self._sections}

    @property
    def functions(self) -> List[Function]:
        return list(self._functions)

    @property
    def symbols(self) -> Dict[str, List[CoreSymbol]]:
        table: Dict[str, List[CoreSymbol]] = {}
        for symbol in self._symbols:
            table.setdefault(symbol.name, []).append(symbol)
        return table

    def read(self, addr: int, length: int) -> bytes:
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data) or length <= 0:
            return b""
        return bytes(self._data[offset:offset + length])

    def write(self, addr: int, data: bytes) -> int:
        offset = addr - self._start
        if offset < 0 or offset > len(self._data):
            return 0
        self._data[offset:offset + len(data)] = data
        return len(data)

    def add_function(self, start: int, name: str, mlil: Any = None, hlil: Any = None, arch: Any = None) -> Function:
        func = Function(self, start, name, mlil, hlil, arch)
        self._functions.append(func)
        return func

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        for segment in self._segments:
            if segment.start <= addr < segment.end:
                return segment
        return None

    def reanalyze(self) -> None:
        self.reanalyzed += 1

    def get_function_at(self, addr: int, plat: Any = None) -> Optional[Function]:
        for func in self._functions:
            if func.start == addr:
                return func
        return None

    def add_symbol(self, symbol: CoreSymbol) -> None:
        self._symbols.append(symbol)

    def get_symbols_of_type(self, sym_type: SymbolType, start: Optional[int] = None, length: Optional[int] = None,
                            namespace: Any = None) -> List[CoreSymbol]:
        return [symbol for symbol in self._symbols if symbol.type == sym_type]

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Optional[bool] = None) -> None:
        # Real metadata is serialised: tuples come back as lists and aliasing is impossible.
        self.metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata:
            raise KeyError(key)
        return json.loads(json.dumps(self.metadata[key]))

    def remove_metadata(self, key: str) -> None:
        self.metadata.pop(key, None)

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        self.transactions += 1
        try:
            yield
        except BaseException:
            self.rolled_back += 1
            raise

    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        self.reports.append((title, contents, plaintext))


FakeBinaryView = BinaryView


# ---------------------------------------------------------------------------
# test helpers
# ---------------------------------------------------------------------------


def _reset() -> None:
    """Forget everything recorded so far (registrations, logs, prompts)."""
    global UI_ENABLED
    LOG.clear()
    RESPONSES.clear()
    PROMPTS.clear()
    MESSAGES.clear()
    REPORTS.clear()
    Settings._reset()
    PluginCommand._reset()
    BackgroundTaskThread.started = []
    BackgroundTaskThread.auto_cancel_after = None
    Workflow._reset()
    UI_ENABLED = False


_reset()
