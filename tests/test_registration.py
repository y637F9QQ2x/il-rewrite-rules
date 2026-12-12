"""Load the plugin exactly as Binary Ninja does: the repository folder imported as a package.

Vector35 chooses the install folder name, so the entry point is imported under a
random package name here; any absolute import of the inner package would either
fail or load a second copy under the plain name, which the tests detect.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import pytest

import binaryninja as bn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = "il_rewrite"
MENU = "IL Rewrite Rules\\"
EXPECTED_COMMANDS = [
    ("function", MENU + "Find Simplifications in Current Function"),
    ("function", MENU + "Find Simplifications in Current Function (HLIL)"),
    ("view", MENU + "Find Simplifications in All Functions"),
    ("function", MENU + "Rewrite IL of Current Function"),
    ("function", MENU + "Restore Original IL of Current Function"),
    ("function", MENU + "Show IL Rewrites Applied to Current Function"),
    ("view", MENU + "Reanalyze with Current Rules"),
    ("view", MENU + "Verify Active Rules"),
    ("view", MENU + "Show Active Rules"),
    ("view", MENU + "Test a Rule..."),
    ("function", MENU + "Test a Rule on Current Function..."),
    ("view", MENU + "Export Rules..."),
    ("view", MENU + "Export Last Findings..."),
    ("view", MENU + "Remove IL Rewrite Comments"),
]


def _load_entry(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _unload(name: str) -> None:
    for module_name in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module_name]


def _plain_package_modules():
    return {m for m in sys.modules if m == PACKAGE_DIR or m.startswith(PACKAGE_DIR + ".")}


def test_entry_point_registers_under_a_random_package_name():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    before = _plain_package_modules()
    try:
        _load_entry(name)
        plugin = sys.modules[f"{name}.{PACKAGE_DIR}.plugin"]
        for module in ("bn_adapter", "core.expr", "core.pattern", "core.matcher", "core.rewriter",
                       "core.rule_packs", "core.equivalence"):
            assert f"{name}.{PACKAGE_DIR}.{module}" in sys.modules, module
        assert _plain_package_modules() == before

        registered = [(command.kind, command.name) for command in bn.PluginCommand.registered]
        assert registered == EXPECTED_COMMANDS
        assert registered == [(kind, command) for kind, command, _, _, _ in plugin.COMMANDS]
        # the core adds the boolean setting that switches the activity on and off
        assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS} | {plugin.ACTIVITY_NAME}
        assert bn.Settings.rejected == []
        assert bn.Workflow.registrations == ["core.function.metaAnalysis", "core.function.objectiveC"]

        # a second call is a no-op
        assert plugin.register() is False
        assert len(bn.PluginCommand.registered) == len(EXPECTED_COMMANDS)
        assert bn.Workflow.registrations == ["core.function.metaAnalysis", "core.function.objectiveC"]
    finally:
        _unload(name)


def test_every_command_runs_from_the_random_package():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    try:
        _load_entry(name)
        bv = bn.BinaryView(b"\x00" * 16)
        func = bv.add_function(0, "f", None)
        for command in bn.PluginCommand.registered:
            args = (bv, func) if command.kind == "function" else (bv,)
            assert command.is_valid(*args) is True
        simplify = next(c for c in bn.PluginCommand.registered if c.name.endswith("Find Simplifications in Current Function"))
        task = simplify.action(bv, func)
        assert task.finished and len(bv.reports) == 1
    finally:
        _unload(name)


def test_entry_point_swallows_import_error_without_binary_ninja(monkeypatch):
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # makes "import binaryninja" raise ImportError
    try:
        module = _load_entry(name)
        assert module.__name__ == name
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)


def test_import_errors_inside_the_plugin_are_not_hidden(monkeypatch):
    """A broken module of the plugin must reach Binary Ninja's log, not silently drop every command."""
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, f"{name}.{PACKAGE_DIR}.core.report", None)  # its import now fails
    try:
        with pytest.raises(ImportError, match="core.report"):
            _load_entry(name)
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)


def test_entry_point_is_silent_when_imported_as_a_plain_module():
    """A tool that imports the file on its own (no parent package) gets no error and no registrations."""
    name = "entry_" + uuid.uuid4().hex[:12]
    # submodule_search_locations=None: a top-level module, not a package (the relative import has no parent)
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"),
                                                  submodule_search_locations=None)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.__package__ and not hasattr(module, "_r")
    assert bn.PluginCommand.registered == []
