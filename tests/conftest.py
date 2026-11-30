"""Test bootstrap: the fake ``binaryninja`` package must win over any real one.

The fake package directory is inserted at the front of ``sys.path`` (and any
already-imported ``binaryninja`` modules are dropped) before anything imports
the plugin.  The repository root follows, so ``import il_rewrite`` resolves to
the package under test, and this directory, for the shared test helpers.
"""

from __future__ import annotations

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
FAKE_DIR = os.path.join(TESTS_DIR, "fake_binaryninja")

for _path in (TESTS_DIR, REPO_ROOT, FAKE_DIR):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
for _name in [name for name in sys.modules if name == "binaryninja" or name.startswith("binaryninja.")]:
    del sys.modules[_name]

import binaryninja  # noqa: E402  (the fake, by construction)
import pytest  # noqa: E402

assert getattr(binaryninja, "FAKE", False), "the real binaryninja module was imported"


@pytest.fixture(autouse=True)
def _fresh_fake_api():
    """Every test starts with an empty fake API state."""
    binaryninja._reset()
    yield
    binaryninja._reset()


@pytest.fixture
def bn():
    return binaryninja


@pytest.fixture
def plugin_env(monkeypatch):
    """Plugin module with registered settings and an empty rule cache."""
    from il_rewrite import plugin

    monkeypatch.setattr(plugin, "_REGISTERED", False)
    for store in (plugin.CACHE, plugin.REWRITES, plugin.LAST_FINDINGS):
        store.clear()
    plugin._register_settings()
    yield plugin
    for store in (plugin.CACHE, plugin.REWRITES, plugin.LAST_FINDINGS):
        store.clear()
