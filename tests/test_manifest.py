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
    # every command, with its menu path, and the structure the newest plugins use
    for _, name, _, _, _ in plugin.COMMANDS:
        command = name.split("\\", 1)[1]
        assert f"Plugins > IL Rewrite Rules > {command}" in long, command
    assert "## Features" in long and "## Usage" in long
    # verification of user rules depends on a setting; the text must not claim every rule is always checked
    assert "checks every rule" not in long and "il_rewrite.verifyUserRules" in long


def test_version(manifest):
    from il_rewrite import __version__

    assert manifest["version"] == "1.0.4" == __version__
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
    """Only a missing Binary Ninja (or a plain import by a tool) is silent; other import errors reach the log."""
    assert _read("__init__.py") == (
        "try:\n"
        "    from .il_rewrite.plugin import register as _r\n"
        "\n"
        "    _r()\n"
        "except ImportError as _exc:\n"
        "    # Nothing to register without Binary Ninja, or when a tool (pytest, a linter) imports\n"
        "    # this file on its own.  Any other import failure inside the plugin package is a real\n"
        "    # error: let it reach Binary Ninja's log instead of silently hiding the plugin.\n"
        "    if __package__ and (_exc.name or \"\").partition(\".\")[0] != \"binaryninja\":\n"
        "        raise\n"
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
    for key, properties in plugin.SETTINGS:
        assert key in readme, key
        assert f"| `{key}` | {properties['title']} |" in readme, key
    assert plugin.ACTIVITY_NAME in readme
    # the opt-in variables of the Development section
    assert "BN_INSTALL_DIR" in readme and "z3-solver" in readme
    assert 'python -m pip install pytest "coverage[toml]"' in readme
    assert "python -m coverage run -m pytest tests/ -v" in readme and "python -m coverage report" in readme


def test_readme_credits_the_prior_art():
    readme = _read("README.md")
    prior = readme.index("## Prior art")
    assert readme.index("## Limitations") < prior < readme.index("## Development")
    section = readme[prior:readme.index("## Development")]
    flat = " ".join(section.split())
    for credit in ("D-810", "gitlab.com/eshard/d810", "eShard", "d810-ng", "herast", "github.com/Mizari/herast",
                   "HRAST", "github.com/sibears/HRAST", "gooMBA", "github.com/HexRaysSA/goomba", "Hex-Rays", "SSPAM",
                   "github.com/quarkslab/sspam", "Arybo", "github.com/quarkslab/arybo", "Quarkslab", "SiMBA",
                   "github.com/DenuvoSoftwareSolutions/SiMBA", "GAMBA", "github.com/DenuvoSoftwareSolutions/GAMBA",
                   "Benjamin Reichenwallner", "Peter Meerwald-Stadler", "msynth", "github.com/mrphrazer/msynth",
                   "Tim Blazytko", "Moritz Schloegel", "obfuscation_analysis", "Nicolò Altamura", "MBASED",
                   "github.com/bliutech/mbased", "Yongxin Zhou", "Hacker's Delight"):
        assert credit in flat, credit
    # each project's license, as published
    for license_name in ("AGPL-3.0", "BSD-3-Clause", "GPL-3.0", "GPL-2.0", "MIT", "no license file"):
        assert license_name in flat, license_name
    assert ("No code from these projects is used; this implementation follows the public Binary Ninja Python API "
            "documentation.") in flat
    assert "No rule sets from them are used either" in flat
    assert "not affiliated with or endorsed by" in flat
    # credit, not comparison: no claims of being first, only, best, better or faster
    for claim in ("first ", "only plugin", "the only", "best", "better", "faster", "superior", "unlike",
                  "outperform"):
        assert claim not in flat.lower(), claim


def test_readme_license_section_and_third_party_notices():
    readme = _read("README.md")
    section = readme[readme.index("## License"):]
    assert readme.endswith("\n\nMIT, see [LICENSE](LICENSE).\n")
    for notice in ("[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)", "sample_plugin", "binaryninja-api",
                   "Vector 35", "Z3Prover/z3"):
        assert notice in section, notice
    notices = _read("THIRD-PARTY-NOTICES.md")
    assert "\r" not in notices
    for part in ("## Vector35/sample_plugin", "`.github/workflows/release.yml`", "## Vector35/binaryninja-api",
                 "`tests/fake_binaryninja/binaryninja/__init__.py`", "Copyright (c) 2015-2026 Vector 35 Inc"):
        assert part in notices, part
    # both upstream license texts are reproduced in full
    assert notices.count("Permission is hereby granted, free of charge") == 2
    assert notices.count("THE SOFTWARE IS PROVIDED \"AS IS\"") == 2


def test_plugin_json_byte_format():
    """UTF-8 without BOM, LF, 2-space indent, ensure_ascii=False and a trailing newline, byte for byte."""
    with open(os.path.join(ROOT, "plugin.json"), "rb") as handle:
        raw = handle.read()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw and raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    data = json.loads(raw.decode("utf-8"))
    assert raw == (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
