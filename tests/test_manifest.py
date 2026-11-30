from __future__ import annotations

import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
LICENSE_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


@pytest.fixture(scope="module")
def manifest():
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8", newline="") as handle:
        return handle.read()


def test_required_keys_and_types(manifest):
    for key, expected in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], expected), key
        assert not isinstance(manifest[key], bool), key
    assert manifest["pluginmetadataversion"] == 2


def test_name(manifest):
    name = manifest["name"]
    assert name == "IL Rewrite Rules"
    assert 0 < len(name) <= 64
    assert not any(word in name.lower() for word in FORBIDDEN_NAME_WORDS)


def test_type_api_platforms(manifest):
    assert manifest["type"] == ["core", "helper"]
    assert set(manifest["type"]) <= ALLOWED_TYPES
    assert manifest["api"] == ["python3"]
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["installinstructions"]) == set(manifest["platforms"])
    assert all(isinstance(text, str) and text for text in manifest["installinstructions"].values())


def test_descriptions(manifest):
    assert manifest["description"] == "User-defined MLIL simplification rules"
    assert 0 < len(manifest["description"]) <= 50
    long = manifest["longdescription"]
    # The Extension Manager shows this text: it must explain the report-only commands, the opt-in activity
    # and the rule language, and stay in step with the command names.
    from il_rewrite import plugin

    assert 200 < len(long) <= 4000
    for phrase in ("report only", "Rewrite IL of Current Function", plugin.ACTIVITY_NAME, "where", "?x::32"):
        assert phrase in long, phrase
    names = {name.split("\\", 1)[1].rstrip(".") for _, name, _, _, _ in plugin.COMMANDS}
    assert "Find Simplifications in Current Function" in names and "Verify Active Rules" in names


def test_version(manifest):
    from il_rewrite import __version__

    assert manifest["version"] == "1.0.0" == __version__
    assert VERSION_RE.match(manifest["version"])


def test_author_dependencies_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["dependencies"] == {}
    assert manifest["minimumbinaryninjaversion"] == 10601


def test_license(manifest):
    assert _read("LICENSE") == LICENSE_TEXT
    assert manifest["license"] == {"name": "MIT", "text": LICENSE_TEXT}


def test_repository_files():
    for name in ("plugin.json", "LICENSE", "README.md", "__init__.py", "pyproject.toml", ".gitignore"):
        assert os.path.isfile(os.path.join(ROOT, name)), name
    for name in ("__init__.py", "plugin.py", "bn_adapter.py", os.path.join("core", "__init__.py")):
        assert os.path.isfile(os.path.join(ROOT, "il_rewrite", name)), name


def test_entry_point():
    assert _read("__init__.py") == (
        "try:\n    from .il_rewrite.plugin import register as _r\n    _r()\nexcept ImportError:\n    pass\n"
    )


def test_gitignore():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= entries


def test_pytest_configuration():
    text = _read("pyproject.toml")
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text


def test_readme_mentions_the_commands_and_settings():
    from il_rewrite import plugin

    readme = _read("README.md")
    for _, name, _, _, _ in plugin.COMMANDS:
        assert name.split("\\", 1)[1] in readme, name
    for key, _ in plugin.SETTINGS:
        assert key in readme, key
    assert plugin.ACTIVITY_NAME in readme
