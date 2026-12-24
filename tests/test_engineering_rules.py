"""Static checks of the engineering rules (imports, syntax level, purity of the core, repository hygiene)."""

from __future__ import annotations

import ast
import io
import json
import os
import sys
import tokenize

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "il_rewrite")
CORE = os.path.join(PACKAGE, "core")
CORE_MODULES = (
    "__init__", "annotate", "canonical", "config", "equivalence", "errors", "evaluate", "expr", "guard",
    "lexer", "limits", "matcher", "pattern", "printer", "report", "rewriter", "rule_packs", "ruleset", "sugar",
)
FORBIDDEN_MODULES = {"subprocess", "socket", "ssl", "urllib", "http", "requests", "ctypes", "pickle", "marshal",
                     "shelve", "ftplib", "smtplib", "telnetlib", "xmlrpc", "asyncio", "multiprocessing", "webbrowser",
                     "tomllib"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input", "print"}
FORBIDDEN_ATTRIBUTES = {("typing", "Self"), ("typing", "override")}
DANGEROUS_OS = {
    "system", "popen", "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe", "startfile", "fork", "forkpty",
    "remove", "unlink", "rmdir", "removedirs",
}
DELETE_ALLOWED = {(os.path.join(PACKAGE, "fileio.py"), "_delete_own_temporary")}
"""The one file deletion: ``fileio._delete_own_temporary`` removes the temporary file a failed atomic write created."""
FILE_MODULES = {"os", "tempfile", "shutil", "pathlib", "glob"}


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
        "__init__.py", "bn_adapter.py", "fileio.py", "plugin.py", "smt.py"}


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


#: Names that do not exist on Python 3.10 (3.11 added the exception groups and ``datetime.UTC``).
_NEWER_NAMES = {"ExceptionGroup", "BaseExceptionGroup"}
_STRING_PREFIX = "rRbBuUfF"


def _fstring_quote_reuse(source):
    """``(line, text)`` of strings that reuse an enclosing f-string's quotes (valid only from Python 3.12 on).

    Only Python 3.12 and later tokenize f-strings into parts; on older
    versions such a string is already a syntax error for ``ast.parse``.
    """
    start = getattr(tokenize, "FSTRING_START", None)
    if start is None:
        return []
    end = tokenize.FSTRING_END
    enclosing = []
    hits = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in (start, tokenize.STRING):
            quote = token.string.lstrip(_STRING_PREFIX)
            if any(quote.startswith(outer) for outer in enclosing):
                hits.append((token.start[0], token.string))
            if token.type == start:
                enclosing.append(quote)
        elif token.type == end and enclosing:
            enclosing.pop()
    return hits


@pytest.mark.parametrize("path", ALL_FILES, ids=_rel)
def test_python_310_names_and_fstrings(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            assert node.id not in _NEWER_NAMES, (node.id, _rel(path))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) != ("datetime", "UTC"), _rel(path)
        elif isinstance(node, ast.ImportFrom) and node.module == "datetime":
            assert "UTC" not in {alias.name for alias in node.names}, _rel(path)
    assert _fstring_quote_reuse(source) == [], _rel(path)


@pytest.mark.skipif(not hasattr(tokenize, "FSTRING_START"), reason="f-strings are tokenized in parts from 3.12 on")
def test_fstring_quote_reuse_is_detected():
    nested = 'f"{x["k"]}"\n'
    assert _fstring_quote_reuse(nested) == [(1, '"k"')]
    assert _fstring_quote_reuse("f'{x[\"k\"]}'\n") == []
    assert _fstring_quote_reuse('f"""{x["k"]}"""\n') == []
    assert _fstring_quote_reuse('f"{f"{y}"}"\n') == [(1, 'f"')]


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


def _references(tree):
    """``(enclosing function name or None, node)`` for every node of ``tree``."""
    found = []

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            found.append((function, child))
            visit(child, child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function)

    visit(tree, None)
    return found


@pytest.mark.parametrize("path", PACKAGE_FILES + [os.path.join(ROOT, "__init__.py")], ids=_rel)
def test_no_processes_or_file_deletion(path):
    """``os.system/popen/spawn*/exec*/startfile/fork/remove/unlink/rmdir`` only where explicitly allowed."""
    for function, node in _references(_tree(path)):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            assert not {alias.name for alias in node.names} & DANGEROUS_OS, _rel(path)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os":
            if node.attr in DANGEROUS_OS:
                allowed = node.attr in ("remove", "unlink") and (path, function) in DELETE_ALLOWED
                assert allowed, f"{_rel(path)}:{node.lineno} uses os.{node.attr}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("unlink", "rmtree", "rmdir"):
                assert (path, function) in DELETE_ALLOWED, f"{_rel(path)}:{node.lineno} deletes files"


def test_the_one_deletion_is_where_the_allowlist_says():
    """The allowlist must not outlive the code it allows."""
    for path, function in DELETE_ALLOWED:
        users = [name for name, node in _references(_tree(path))
                 if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os"
                 and node.attr in DANGEROUS_OS]
        assert users == [function], (path, users)


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in FILE_MODULES, (alias.name, _rel(path))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert (node.module or "").split(".")[0] not in FILE_MODULES, (node.module, _rel(path))
            if node.module in ("io", "codecs"):
                assert not {alias.name for alias in node.names} & {"open", "open_code", "FileIO"}, _rel(path)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id != "open", f"{_rel(path)}:{node.lineno} opens a file"
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                assert (func.value.id, func.attr) not in {("io", "open"), ("io", "open_code"), ("io", "FileIO"),
                                                          ("codecs", "open")}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("write_text", "write_bytes", "read_text", "read_bytes", "mkdir"), _rel(path)


def test_entry_point_has_the_required_shape():
    """``try: from .il_rewrite.plugin import register as _r; _r()``; only a missing Binary Ninja is silent."""
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1 and first.module == "il_rewrite.plugin"
    assert [(alias.name, alias.asname) for alias in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"
    assert except_handler.name == "_exc"
    (guard,) = except_handler.body
    assert isinstance(guard, ast.If) and [type(node) for node in guard.body] == [ast.Raise]
    condition = ast.unparse(guard.test)
    assert "__package__" in condition and "_exc.name" in condition and "'binaryninja'" in condition


def _raw(name):
    with open(os.path.join(ROOT, name), "rb") as handle:
        return handle.read()


def test_line_endings_are_normalised_by_git():
    assert _raw(".gitattributes") == b"* text=auto eol=lf\n"


def test_ci_runs_every_os_and_python_version():
    ci = _raw(os.path.join(".github", "workflows", "ci.yml")).decode("utf-8")
    assert "fail-fast: false" in ci
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert "macos" not in ci.lower()  # GitHub's scarce macOS runners get cancelled under load
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in ci
    assert "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci


def test_release_workflow_is_the_vector35_one():
    release = _raw(os.path.join(".github", "workflows", "release.yml")).decode("utf-8")
    assert "uses: Vector35/plugin_actions@v1" in release and "workflow_dispatch:" in release


def test_core_coverage_threshold_is_enforced():
    pyproject = _raw("pyproject.toml").decode("utf-8")
    assert "fail_under = 90" in pyproject and 'include = ["il_rewrite/core/*"]' in pyproject
    assert "branch = true" in pyproject


def test_install_instructions_are_the_suite_text():
    manifest = json.loads(_raw("plugin.json").decode("utf-8"))
    instructions = manifest["installinstructions"]
    assert sorted(instructions) == ["Darwin", "Linux", "Windows"]
    assert set(instructions.values()) == {"Install via the Extension Manager (Plugins > Manage Extensions)."}


ATTRIBUTION_PHRASES = ("co-authored" + "-by", "generated " + "with", "anthro" + "pic", "clau" + "de")
"""Spelled in pieces so that this file does not match itself."""


def test_no_ai_attribution_in_shipped_files():
    shipped = PACKAGE_FILES + [os.path.join(ROOT, name) for name in ("__init__.py", "README.md", "plugin.json",
                                                                     "pyproject.toml", "LICENSE")]
    for path in shipped:
        with open(path, encoding="utf-8") as handle:
            lowered = handle.read().lower()
        for phrase in ATTRIBUTION_PHRASES:
            assert phrase not in lowered, f"{_rel(path)} mentions {phrase!r}"


def test_no_author_byline_in_the_readme():
    """The author's name belongs in LICENSE and plugin.json only; the README ends with the plain license line."""
    readme = _raw("README.md").decode("utf-8")
    for byline in ("by Kazuma", "Author:", "Authors:", "Created by", "Written by", "Maintained by", "Matsumoto"):
        assert byline not in readme, byline
    assert readme.endswith("\n\nMIT, see [LICENSE](LICENSE).\n")


PERSONAL_PATH_MARKERS = ("c:/users/", "c:\\users\\", "c:/" + "tools", "c:\\" + "tools", "/home/", "/users/", "appdata")
"""Lower-case fragments of machine or home-directory paths that no shipped file may contain."""


def test_no_personal_paths_in_shipped_files():
    shipped = PACKAGE_FILES + [os.path.join(ROOT, name) for name in (
        "__init__.py", "README.md", "plugin.json", "pyproject.toml", "LICENSE", "THIRD-PARTY-NOTICES.md",
        ".gitignore", ".gitattributes", os.path.join(".github", "workflows", "ci.yml"),
        os.path.join(".github", "workflows", "release.yml"))]
    for path in shipped:
        with open(path, encoding="utf-8") as handle:
            lowered = handle.read().lower().replace("\\\\", "\\")  # JSON escapes backslashes
        for marker in PERSONAL_PATH_MARKERS:
            assert marker not in lowered, f"{_rel(path)} contains a machine path ({marker})"


@pytest.mark.parametrize("path", PACKAGE_FILES + [os.path.join(ROOT, "__init__.py")], ids=_rel)
def test_package_files_are_utf8_lf_without_bom(path):
    raw = _raw(os.path.relpath(path, ROOT))
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw, _rel(path)
    raw.decode("utf-8")
