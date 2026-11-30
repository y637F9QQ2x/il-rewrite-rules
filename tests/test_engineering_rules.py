"""Static checks of the engineering rules (imports, syntax level, purity of the core)."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "il_rewrite")
CORE = os.path.join(PACKAGE, "core")
CORE_MODULES = (
    "__init__", "annotate", "canonical", "config", "equivalence", "errors", "evaluate", "expr", "fileio", "guard",
    "lexer", "limits", "matcher", "pattern", "printer", "report", "rewriter", "rule_packs", "ruleset", "sugar",
)
FORBIDDEN_MODULES = {"subprocess", "socket", "urllib", "http", "requests", "ctypes", "pickle", "marshal", "shelve",
                     "ftplib", "smtplib", "telnetlib", "xmlrpc", "asyncio", "multiprocessing", "webbrowser", "tomllib"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input", "print"}
FORBIDDEN_ATTRIBUTES = {("os", "system"), ("os", "popen"), ("os", "exec"), ("typing", "Self"), ("typing", "override")}


def _files(directory):
    for base, _, names in os.walk(directory):
        if "__pycache__" in base:
            continue
        for name in sorted(names):
            if name.endswith(".py"):
                yield os.path.join(base, name)


def _tree(path):
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


PACKAGE_FILES = list(_files(PACKAGE))
CORE_FILES = list(_files(CORE))
ALL_FILES = PACKAGE_FILES + [os.path.join(ROOT, "__init__.py")] + list(_files(os.path.join(ROOT, "tests")))


def _rel(path):
    return os.path.relpath(path, ROOT)


def test_layout():
    assert {os.path.splitext(os.path.basename(p))[0] for p in CORE_FILES} == set(CORE_MODULES)
    assert {os.path.basename(p) for p in PACKAGE_FILES if os.path.dirname(p) == PACKAGE} == {
        "__init__.py", "bn_adapter.py", "plugin.py", "smt.py"}


def test_smt_backend_imports_only_the_standard_library_and_optionally_z3():
    """The z3 back end lives outside the core; z3 is imported lazily, inside a function, and nothing else is."""
    tree = _tree(os.path.join(PACKAGE, "smt.py"))
    stdlib = set(sys.stdlib_module_names)
    top_level = {id(node) for node in tree.body}
    lazy = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "z3":
                    assert id(node) not in top_level
                    lazy.append(alias.name)
                else:
                    assert alias.name.split(".")[0] in stdlib, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert (node.module or "").split(".")[0] in stdlib, node.module
    assert lazy == ["z3"]


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_is_pure_standard_library(path):
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top != "binaryninja" and top in stdlib, (alias.name, _rel(path))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top = (node.module or "").split(".")[0]
            assert top != "binaryninja" and top in stdlib, (node.module, _rel(path))


@pytest.mark.parametrize("path", PACKAGE_FILES + [os.path.join(ROOT, "__init__.py")], ids=_rel)
def test_package_imports_are_relative(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("il_rewrite") for alias in node.names), _rel(path)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert not (node.module or "").startswith("il_rewrite"), (node.module, _rel(path))


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dangerous_constructs(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in FORBIDDEN_MODULES, (alias.name, _rel(path))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert (node.module or "").split(".")[0] not in FORBIDDEN_MODULES, (node.module, _rel(path))
            if node.module == "typing":
                assert not {alias.name for alias in node.names} & {"Self", "override"}, _rel(path)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in FORBIDDEN_CALLS, (node.func.id, _rel(path))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in FORBIDDEN_ATTRIBUTES, (node.attr, _rel(path))


@pytest.mark.parametrize("path", ALL_FILES, ids=_rel)
def test_python_310_syntax(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    ast.parse(source, filename=path, feature_version=(3, 10))
    tree = ast.parse(source)
    for node in ast.walk(tree):
        assert type(node).__name__ not in ("TypeAlias", "TypeVar", "ParamSpec", "TypeVarTuple", "TryStar"), _rel(path)


@pytest.mark.parametrize("path", [p for p in PACKAGE_FILES if os.path.basename(p) != "__init__.py" or os.path.dirname(p) == CORE], ids=_rel)
def test_future_annotations(path):
    body = _tree(path).body
    imports = [node for node in body if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    assert imports and any(alias.name == "annotations" for alias in imports[0].names), _rel(path)


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_mutable_module_state(path):
    mutable = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
    for node in _tree(path).body:
        targets = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if not names or names == ["__all__"]:
            continue
        assert not isinstance(value, mutable), (names, _rel(path))
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in ("list", "dict", "set", "bytearray"), (names, _rel(path))
        assert not any(isinstance(node, ast.Global) for node in ast.walk(_tree(path))), _rel(path)


def test_only_plugin_layer_touches_binary_ninja():
    users = []
    for path in PACKAGE_FILES:
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Import) and any(alias.name == "binaryninja" for alias in node.names):
                users.append(os.path.basename(path))
            if isinstance(node, ast.ImportFrom) and node.module == "binaryninja":
                users.append(os.path.basename(path))
    assert set(users) == {"bn_adapter.py", "plugin.py"}
