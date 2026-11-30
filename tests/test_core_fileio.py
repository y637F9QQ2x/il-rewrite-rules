from __future__ import annotations

import os

import pytest

from il_rewrite.core.errors import ConfigError, ParseError
from il_rewrite.core.fileio import file_signature, read_text_file, write_text_file


def test_read(tmp_path):
    path = tmp_path / "rules.txt"
    path.write_bytes("﻿a: ?x ^ ?x => 0\n# é\n".encode("utf-8"))
    assert read_text_file(str(path)) == "a: ?x ^ ?x => 0\n# é\n"


def test_read_limits_and_encoding(tmp_path):
    path = tmp_path / "big.txt"
    path.write_bytes(b"x" * 11)
    assert read_text_file(str(path), max_bytes=11) == "x" * 11
    with pytest.raises(ParseError, match="larger than 10 bytes"):
        read_text_file(str(path), max_bytes=10)
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"ok\xff\xfe")
    with pytest.raises(ParseError, match="byte 2"):
        read_text_file(str(bad))


@pytest.mark.parametrize("path", ["", "   ", None, 5, "a\x00b"])
def test_bad_paths(path):
    with pytest.raises(ConfigError):
        read_text_file(path)  # type: ignore[arg-type]


def test_unreadable(tmp_path):
    with pytest.raises(ConfigError):
        read_text_file(str(tmp_path / "missing.txt"))
    with pytest.raises(ConfigError):
        read_text_file(str(tmp_path))


def test_write(tmp_path):
    path = tmp_path / "out.rules"
    write_text_file(str(path), "a: ?x ^ ?x => 0\n")
    write_text_file(str(path), "b: ?x - ?x => 0\nµ\n")
    assert path.read_text(encoding="utf-8") == "b: ?x - ?x => 0\nµ\n"
    assert sorted(os.listdir(tmp_path)) == ["out.rules"]


def test_write_errors(tmp_path):
    with pytest.raises(ConfigError):
        write_text_file(str(tmp_path / "missing" / "out.rules"), "x")
    with pytest.raises(ConfigError):
        write_text_file(str(tmp_path / "out.rules"), b"x")  # type: ignore[arg-type]
    target = tmp_path / "dir"
    target.mkdir()
    with pytest.raises(ConfigError):
        write_text_file(str(target), "x")
    assert sorted(os.listdir(tmp_path)) == ["dir"]


def test_signature(tmp_path):
    path = tmp_path / "r.txt"
    assert file_signature(str(path)) == (str(path), None, None)
    path.write_text("abc", encoding="utf-8")
    signature = file_signature(str(path))
    assert signature[0] == str(path) and signature[1] == 3 and isinstance(signature[2], int)
