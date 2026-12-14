"""Check the Binary Ninja API surface the plugin uses against a real installation.

The real ``binaryninja`` package cannot be imported without a licensed core,
so its Python sources are parsed with ``ast`` instead.  The module is skipped
when no installation is found; set ``BN_INSTALL_DIR`` to point at one.
"""

from __future__ import annotations

import ast
import enum
import inspect
import os
import sys

import binaryninja as fake
import pytest


def _candidates():
    env = os.environ.get("BN_INSTALL_DIR")
    if env:
        yield env
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield os.path.join(local, "Programs", "Vector35", "BinaryNinja")
    yield r"C:\Program Files\Vector35\BinaryNinja"
    yield "/Applications/Binary Ninja.app/Contents/Resources"
    yield os.path.expanduser("~/binaryninja")
    yield "/opt/binaryninja"


def _api_dir():
    for base in _candidates():
        path = os.path.join(base, "python", "binaryninja")
        if os.path.isfile(os.path.join(path, "__init__.py")) and os.path.isfile(os.path.join(path, "workflow.py")):
            return path
    return None


API = _api_dir()
if API is None:
    pytest.skip("no Binary Ninja installation found (set BN_INSTALL_DIR)", allow_module_level=True)

_TREES = {}


def tree(module):
    if module not in _TREES:
        with open(os.path.join(API, module), encoding="utf-8") as handle:
            _TREES[module] = ast.parse(handle.read())
    return _TREES[module]


def find_class(module, name):
    for node in tree(module).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"{module}: class {name} not found")


def members(module, class_name, name):
    container = find_class(module, class_name).body if class_name else tree(module).body
    found = []
    for node in container:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            found.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            found.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            found.append(node)
    if not found:
        raise AssertionError(f"{module}: {class_name or '<module>'}.{name} not found")
    return found


def parameters(function):
    args = function.args
    names = [arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs]
    return [name for name in names if name not in ("self", "cls")]


def _decorators(node):
    return [ast.unparse(item) for item in getattr(node, "decorator_list", [])]


# (module, class or None, member, expected leading parameters; None for attributes/properties)
SIGNATURES = [
    ("plugin.py", "PluginCommand", "register", ["name", "description", "action", "is_valid"]),
    ("plugin.py", "PluginCommand", "register_for_function", ["name", "description", "action", "is_valid"]),
    ("plugin.py", "BackgroundTaskThread", "__init__", ["initial_progress_text", "can_cancel"]),
    ("plugin.py", "BackgroundTaskThread", "start", []),
    ("plugin.py", "BackgroundTask", "progress", None),
    ("plugin.py", "BackgroundTask", "cancelled", None),
    ("plugin.py", "BackgroundTask", "finish", []),
    ("settings.py", "Settings", "register_group", ["group", "title"]),
    ("settings.py", "Settings", "register_setting", ["key", "properties"]),
    ("settings.py", "Settings", "contains", ["key"]),
    ("settings.py", "Settings", "get_bool", ["key", "resource"]),
    ("settings.py", "Settings", "get_integer", ["key", "resource"]),
    ("settings.py", "Settings", "get_integer_with_scope", ["key", "resource", "scope"]),
    ("settings.py", "Settings", "get_string", ["key", "resource"]),
    ("settings.py", "Settings", "get_string_list", ["key", "resource"]),
    ("settings.py", "Settings", "set_bool", ["key", "value", "resource", "scope"]),
    ("workflow.py", "Activity", "__init__", ["configuration", "handle", "action", "eligibility"]),
    ("workflow.py", "Workflow", "__init__", ["name"]),
    ("workflow.py", "Workflow", "clone", ["name", "activity"]),
    ("workflow.py", "Workflow", "register_activity", ["activity", "subactivities"]),
    ("workflow.py", "Workflow", "insert_after", ["activity", "activities"]),
    ("workflow.py", "Workflow", "register", ["configuration"]),
    ("workflow.py", "_WorkflowMetaclass", "__contains__", ["name"]),
    ("workflow.py", "AnalysisContext", "view", None),
    ("workflow.py", "AnalysisContext", "function", None),
    ("workflow.py", "AnalysisContext", "mlil", None),
    ("binaryview.py", "BinaryView", "functions", []),
    ("binaryview.py", "BinaryView", "get_function_at", ["addr"]),
    ("binaryview.py", "BinaryView", "query_metadata", ["key"]),
    ("binaryview.py", "BinaryView", "store_metadata", ["key", "md"]),
    ("binaryview.py", "BinaryView", "remove_metadata", ["key"]),
    ("binaryview.py", "BinaryView", "undoable_transaction", []),
    ("binaryview.py", "BinaryView", "show_markdown_report", ["title", "contents", "plaintext"]),
    ("binaryview.py", "BinaryView", "reanalyze", []),
    ("binaryview.py", "BinaryView", "get_segment_at", ["addr"]),
    ("binaryview.py", "BinaryView", "address_size", []),
    ("binaryview.py", "BinaryView", "file", []),
    ("filemetadata.py", "FileMetadata", "session_id", []),
    ("filemetadata.py", "FileMetadata", "filename", []),
    ("function.py", "Function", "hlil", []),
    ("function.py", "Function", "arch", []),
    ("function.py", "Function", "reanalyze", []),
    ("architecture.py", "Architecture", "endianness", None),
    ("function.py", "Function", "mlil", []),
    ("function.py", "Function", "name", []),
    ("function.py", "Function", "start", []),
    ("function.py", "Function", "get_comment_at", ["addr"]),
    ("function.py", "Function", "set_comment_at", ["addr", "comment"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "instructions", []),
    ("mediumlevelil.py", "MediumLevelILFunction", "translate", ["expr_handler"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "expr", ["operation", "a", "b", "c", "d", "e", "size", "source_location"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "const", ["size", "value", "loc"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "load", ["size", "src", "loc"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "const_pointer", ["size", "value", "loc"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "var", ["size", "src", "loc"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "set_var", ["size", "dest", "src", "loc"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "store", ["size", "dest", "src", "loc"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "call", ["output", "dest", "params", "loc"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "ssa_form", []),
    ("mediumlevelil.py", "MediumLevelILFunction", "get_ssa_var_definition", ["ssa_var"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "get_ssa_var_uses", ["ssa_var"]),
    ("mediumlevelil.py", "MediumLevelILFunction", "finalize", []),
    ("mediumlevelil.py", "MediumLevelILFunction", "generate_ssa_form", []),
    ("mediumlevelil.py", "MediumLevelILFunction", "copy_expr_to", ["expr", "dest", "sub_expr_handler"]),
    ("mediumlevelil.py", "MediumLevelILInstruction", "copy_to", ["dest", "sub_expr_handler"]),
    ("mediumlevelil.py", "MediumLevelILInstruction", "operation", []),
    ("mediumlevelil.py", "MediumLevelILInstruction", "size", []),
    ("mediumlevelil.py", "MediumLevelILInstruction", "address", []),
    ("mediumlevelil.py", "MediumLevelILInstruction", "source_location", []),
    ("mediumlevelil.py", "MediumLevelILInstruction", "detailed_operands", []),
    ("mediumlevelil.py", "MediumLevelILInstruction", "ssa_form", []),
    ("mediumlevelil.py", "MediumLevelILInstruction", "ssa_memory_version", []),
    ("mediumlevelil.py", "MediumLevelILInstruction", "get_ssa_var_version", ["var"]),
    ("mediumlevelil.py", "MediumLevelILInstruction", "function", None),
    ("mediumlevelil.py", "MediumLevelILInstruction", "expr_index", None),
    ("mediumlevelil.py", "MediumLevelILBinaryBase", "left", []),
    ("mediumlevelil.py", "MediumLevelILBinaryBase", "right", []),
    ("mediumlevelil.py", "MediumLevelILUnaryBase", "src", []),
    ("mediumlevelil.py", "MediumLevelILVar", "src", []),
    ("mediumlevelil.py", "MediumLevelILVarSsa", "src", []),
    ("mediumlevelil.py", "MediumLevelILConst", "constant", []),
    ("mediumlevelil.py", "MediumLevelILConstPtr", "constant", []),
    ("mediumlevelil.py", "MediumLevelILLoad", "src", []),
    ("mediumlevelil.py", "MediumLevelILStore", "dest", []),
    ("mediumlevelil.py", "MediumLevelILStore", "src", []),
    ("mediumlevelil.py", "MediumLevelILCall", "dest", []),
    ("mediumlevelil.py", "MediumLevelILCall", "params", []),
    ("mediumlevelil.py", "MediumLevelILVarPhi", "src", []),
    ("mediumlevelil.py", "MediumLevelILCall", "output", []),
    ("mediumlevelil.py", "MediumLevelILLoadSsa", "src_memory", []),
    ("mediumlevelil.py", "MediumLevelILLoadStructSsa", "src_memory", []),
    ("mediumlevelil.py", "MediumLevelILLoadStruct", "src", []),
    ("mediumlevelil.py", "MediumLevelILLoadStruct", "offset", []),
    ("mediumlevelil.py", "MediumLevelILSetVarSsa", "dest", []),
    ("mediumlevelil.py", "MediumLevelILSetVarSsa", "src", []),
    ("mediumlevelil.py", "MediumLevelILVarField", "src", []),
    ("mediumlevelil.py", "MediumLevelILVarField", "offset", []),
    ("mediumlevelil.py", "MediumLevelILVarSsaField", "src", []),
    ("mediumlevelil.py", "MediumLevelILVarSplit", "high", []),
    ("mediumlevelil.py", "MediumLevelILVarSplit", "low", []),
    ("mediumlevelil.py", "MediumLevelILCarryBase", "left", []),
    ("mediumlevelil.py", "MediumLevelILCarryBase", "carry", []),
    ("highlevelil.py", "HighLevelILFunction", "root", []),
    ("highlevelil.py", "HighLevelILInstruction", "operation", []),
    ("highlevelil.py", "HighLevelILInstruction", "size", []),
    ("highlevelil.py", "HighLevelILInstruction", "address", []),
    ("highlevelil.py", "HighLevelILInstruction", "detailed_operands", []),
    ("highlevelil.py", "HighLevelILInstruction", "expr_index", None),
    ("highlevelil.py", "HighLevelILBinaryBase", "left", []),
    ("highlevelil.py", "HighLevelILBinaryBase", "right", []),
    ("highlevelil.py", "HighLevelILUnaryBase", "src", []),
    ("highlevelil.py", "HighLevelILCarryBase", "carry", []),
    ("highlevelil.py", "HighLevelILVar", "var", []),
    ("highlevelil.py", "HighLevelILVarSsa", "var", []),
    ("highlevelil.py", "HighLevelILConst", "constant", []),
    ("highlevelil.py", "HighLevelILConstPtr", "constant", []),
    ("highlevelil.py", "HighLevelILCall", "dest", []),
    ("highlevelil.py", "HighLevelILCall", "params", []),
    ("highlevelil.py", "HighLevelILSplit", "high", []),
    ("highlevelil.py", "HighLevelILSplit", "low", []),
    ("mediumlevelil.py", "SSAVariable", "var", None),
    ("mediumlevelil.py", "SSAVariable", "version", None),
    ("variable.py", "CoreVariable", "identifier", []),
    ("variable.py", "Variable", "name", []),
    ("variable.py", "Variable", "type", []),
    ("interaction.py", None, "get_text_line_input", ["prompt", "title"]),
    ("interaction.py", None, "get_save_filename_input", ["prompt", "ext", "default_name"]),
    ("interaction.py", None, "get_choice_input", ["prompt", "title", "choices"]),
    ("interaction.py", None, "show_message_box", ["title", "text", "buttons", "icon"]),
    ("log.py", None, "log_debug", ["text", "logger"]),
    ("log.py", None, "log_info", ["text", "logger"]),
    ("log.py", None, "log_warn", ["text", "logger"]),
    ("log.py", None, "log_error", ["text", "logger"]),
]


@pytest.mark.parametrize("module, class_name, name, expected", SIGNATURES, ids=lambda v: str(v))
def test_real_api_signature(module, class_name, name, expected):
    nodes = members(module, class_name, name)
    if expected is None:
        return
    functions = [node for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    assert functions, name
    assert parameters(functions[0])[: len(expected)] == expected


_FAKE_OWNERS = {
    "PluginCommand": fake.PluginCommand, "BackgroundTaskThread": fake.BackgroundTaskThread, "Settings": fake.Settings,
    "Activity": fake.Activity, "Workflow": fake.Workflow, "BinaryView": fake.BinaryView, "Function": fake.Function,
    "MediumLevelILFunction": fake.MediumLevelILFunction, "MediumLevelILInstruction": fake.MediumLevelILInstruction,
    "BackgroundTask": fake.BackgroundTask, "Variable": fake.Variable, None: fake,
}


@pytest.mark.parametrize("module, class_name, name, expected",
                         [s for s in SIGNATURES if s[3] and s[1] in _FAKE_OWNERS], ids=lambda v: str(v))
def test_fake_matches_real_signature(module, class_name, name, expected):
    target = getattr(_FAKE_OWNERS[class_name], name)
    target = getattr(target, "fget", target)
    names = [p for p in inspect.signature(target).parameters if p not in ("self", "cls")]
    assert names[: len(expected)] == expected


def test_analysis_context_mlil_is_assignable():
    setters = [node for node in members("workflow.py", "AnalysisContext", "mlil") if "mlil.setter" in _decorators(node)]
    assert setters


def _enum_values(module, class_name):
    values = {}
    for node in find_class(module, class_name).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value.value
    return values


@pytest.mark.parametrize("name", [
    "MediumLevelILOperation", "SymbolType", "HighlightStandardColor", "MessageBoxButtonSet", "MessageBoxIcon",
    "MessageBoxButtonResult", "SettingsScope", "HighLevelILOperation", "Endianness",
])
def test_fake_enum_values_match(name):
    real = _enum_values("enums.py", name)
    for member in getattr(fake, name):
        assert real.get(member.name) == member.value, (name, member.name)


def test_adapter_operation_names_exist():
    from il_rewrite import bn_adapter

    real = _enum_values("enums.py", "MediumLevelILOperation")
    source = inspect.getsource(bn_adapter)
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("MLIL_"):
            names.add(node.value)
    assert names and names <= set(real), sorted(names - set(real))


def test_adapter_hlil_and_extra_tables_use_real_operation_names():
    from il_rewrite import bn_adapter

    real_hlil = _enum_values("enums.py", "HighLevelILOperation")
    real_mlil = _enum_values("enums.py", "MediumLevelILOperation")
    hlil_tables = (bn_adapter.H_BINARY, bn_adapter.H_UNARY, bn_adapter.H_DOUBLE, bn_adapter.H_CARRY)
    assert all(hlil_tables)
    for table in hlil_tables + (bn_adapter.H_VALUE_OPS, bn_adapter.H_UNIQUE_OPS, bn_adapter.H_SIDE_EFFECT_OPS,
                                bn_adapter.H_FIELD_READ_OPS):
        assert {op.name for op in table} <= set(real_hlil)
    assert len(bn_adapter.H_SIDE_EFFECT_OPS) == 7 and len(bn_adapter.H_FIELD_READ_OPS) == 5
    assert len(bn_adapter.DOUBLE) == 6 and len(bn_adapter.CARRY) == 4
    for table in (bn_adapter.DOUBLE, bn_adapter.CARRY):
        assert {op.name for op in table} <= set(real_mlil)


def test_analysis_context_hlil_is_assignable_for_a_future_hlil_activity():
    assert [node for node in members("workflow.py", "AnalysisContext", "hlil") if "hlil.setter" in _decorators(node)]


def _star_exports():
    """Names importable as ``binaryninja.<name>`` (star imports and explicit imports in __init__)."""
    init = tree("__init__.py")
    names = {node.name for node in init.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    for node in init.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if any(alias.name == "*" for alias in node.names):
                path = os.path.join(API, f"{node.module}.py")
                if not os.path.isfile(path):
                    continue
                module_tree = tree(f"{node.module}.py")
                declared = None
                for item in module_tree.body:
                    if isinstance(item, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in item.targets):
                        declared = {elt.value for elt in item.value.elts}
                for item in module_tree.body:
                    found = set()
                    if isinstance(item, (ast.FunctionDef, ast.ClassDef)):
                        found = {item.name}
                    elif isinstance(item, ast.ImportFrom):
                        found = {alias.asname or alias.name for alias in item.names}
                    elif isinstance(item, ast.Assign):
                        found = {t.id for t in item.targets if isinstance(t, ast.Name)}
                    names |= {n for n in found if not n.startswith("_") and (declared is None or n in declared)}
            else:
                names |= {alias.asname or alias.name for alias in node.names}
    return names


def test_plugin_uses_only_exported_names():
    """Every ``binaryninja.X`` attribute and ``from binaryninja import X`` in the plugin exists in the real API."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    referenced = set()
    for name in ("bn_adapter.py", "plugin.py"):
        with open(os.path.join(root, "il_rewrite", name), encoding="utf-8") as handle:
            module_tree = ast.parse(handle.read())
        for node in ast.walk(module_tree):
            if isinstance(node, ast.ImportFrom) and node.module == "binaryninja":
                referenced |= {alias.name for alias in node.names}
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "binaryninja":
                referenced.add(node.attr)
    assert referenced, "no Binary Ninja names found"
    exported = _star_exports()
    assert referenced <= exported, sorted(referenced - exported)
    assert all(hasattr(fake, name) for name in referenced), sorted(n for n in referenced if not hasattr(fake, n))


def test_settings_properties_follow_the_core_schema():
    from il_rewrite import plugin

    allowed = {
        "title", "type", "sorted", "isSerialized", "enum", "enumDescriptions", "minValue", "maxValue", "precision",
        "default", "aliases", "description", "ignore", "message", "readOnly", "optional", "hidden",
        "requiresRestart", "uiSelectionAction",
    }
    for key, properties in plugin.SETTINGS:
        assert set(properties) <= allowed, key
        assert {"title", "type", "description"} <= set(properties), key


def test_python_version_is_supported():
    assert sys.version_info >= (3, 10)
    assert issubclass(fake.MediumLevelILOperation, enum.IntEnum)
