from __future__ import annotations

import json
import random

import pytest

from il_rewrite.core import annotate
from il_rewrite.core.annotate import (
    LEDGER_FORMAT,
    TAG,
    Ledger,
    annotation_line,
    annotation_line_text,
    has_annotations,
    ledger_is_newer,
    merge_annotations,
    parse_ledger,
    strip_annotations,
)
from il_rewrite.core.errors import ParseError
from il_rewrite.core.limits import MAX_COMMENT_LENGTH


class TestLines:
    def test_format(self):
        assert annotation_line("a ^ a", "0", ["xor_self"]) == "[il-rewrite] a ^ a => 0 (xor_self)"
        assert annotation_line("a", "b") == "[il-rewrite] a => b"
        assert annotation_line("a\nb", "c\td", ["r\n"]) == "[il-rewrite] a b => c d (r )"
        long = annotation_line("x" * 1000, "y")
        assert len(long) == 400 and long.endswith("...")

    def test_line_text(self):
        assert annotation_line_text("plain") == "[il-rewrite] plain"
        assert annotation_line_text(f"{TAG} kept") == f"{TAG} kept"
        assert len(annotation_line_text("z" * 900)) == 400


class TestComments:
    def test_merge_keeps_user_text(self):
        merged = merge_annotations("user note\n  [il-rewrite] old one", [annotation_line("a", "b")])
        assert merged == "user note\n[il-rewrite] a => b"
        assert merge_annotations(merged, [annotation_line("a", "b")]) == merged
        assert merge_annotations("", [annotation_line("a", "b"), "", annotation_line("c", "d")]) == (
            "[il-rewrite] a => b\n[il-rewrite] c => d")

    def test_merge_with_nothing_strips(self):
        assert merge_annotations("note\n[il-rewrite] x", []) == "note"
        assert merge_annotations(None, []) == ""

    def test_strip_and_detect(self):
        assert strip_annotations("a\n[il-rewrite] x\nb\n\n") == "a\nb"
        assert strip_annotations("[il-rewrite] only") == ""
        assert strip_annotations(None) == "" and strip_annotations(5) == ""
        assert has_annotations("x\n [il-rewrite] y") and not has_annotations("x") and not has_annotations(None)

    def test_length_cap(self):
        lines = [annotation_line(f"expression {i} " + "x" * 300, "y") for i in range(200)]
        merged = merge_annotations("user", lines)
        assert len(merged) <= MAX_COMMENT_LENGTH
        assert merged.startswith("user\n") and merged.endswith("more")
        assert merged.count(TAG) < 200
        huge_user_text = "u" * (MAX_COMMENT_LENGTH + 10)
        assert merge_annotations(huge_user_text, lines) == huge_user_text


class TestLedger:
    def test_basics(self):
        ledger = Ledger({0x2000: [0x2008, 0x2004], 0x1000: [0x1004]})
        assert ledger.sites() == [(0x1000, 0x1004), (0x2000, 0x2004), (0x2000, 0x2008)]
        assert len(ledger) == 3 and ledger.functions() == (0x1000, 0x2000)
        assert ledger.add(0x1000, 0x1004) is True and len(ledger) == 3
        assert ledger.addresses(0x2000) == (0x2004, 0x2008) and ledger.addresses(0x9999) == ()
        assert ledger.remove_function(0x2000) == (0x2004, 0x2008) and len(ledger) == 1
        assert ledger.remove_function(0x2000) == ()
        assert repr(ledger) == "Ledger(1 sites in 1 functions)"
        assert ledger == Ledger({0x1000: [0x1004]}) and ledger != Ledger()
        assert ledger.__eq__("x") is NotImplemented

    @pytest.mark.parametrize("function, address", [(-1, 0), (0, -1), (True, 1), (0, 1 << 64), (0, "1"), (None, 0), (0, 1.0)])
    def test_invalid_sites(self, function, address):
        assert Ledger().add(function, address) is False

    def test_capacity(self, monkeypatch):
        monkeypatch.setattr(annotate, "MAX_LEDGER_SITES", 3)
        ledger = Ledger()
        assert all(ledger.add(1, address) for address in range(3))
        assert ledger.add(1, 99) is False and ledger.add(2, 5) is False
        assert ledger.functions() == (1,) and len(ledger) == 3

    def test_metadata_round_trip(self):
        ledger = Ledger({0x401000: [0x401010, 0x401020], (1 << 64) - 1: [0]})
        stored = json.loads(json.dumps(ledger.to_metadata()))
        assert stored["format"] == LEDGER_FORMAT and stored["version"] == 1
        restored, dropped = parse_ledger(stored)
        assert restored == ledger and dropped == 0
        assert parse_ledger(None) == (Ledger(), 0)

    @pytest.mark.parametrize("value", [
        5, "text", [], {"format": "other", "version": 1, "sites": []}, {"format": LEDGER_FORMAT, "version": 2, "sites": []},
        {"format": LEDGER_FORMAT, "version": True, "sites": []}, {"format": LEDGER_FORMAT, "version": 1, "sites": {}},
        {"format": LEDGER_FORMAT, "version": 1},
    ])
    def test_malformed(self, value):
        ledger, dropped = parse_ledger(value)
        assert len(ledger) == 0 and dropped == 1
        with pytest.raises(ParseError):
            parse_ledger(value, strict=True)

    def test_bad_entries(self, monkeypatch):
        value = {"format": LEDGER_FORMAT, "version": 1, "sites": [[1, 2], [1], "x", [True, 2], [3, -4], (5, 6), [7, 8, 9]]}
        ledger, dropped = parse_ledger(value)
        assert ledger.sites() == [(1, 2), (5, 6)] and dropped == 5
        with pytest.raises(ParseError):
            parse_ledger(value, strict=True)
        monkeypatch.setattr(annotate, "MAX_LEDGER_SITES", 2)
        many = {"format": LEDGER_FORMAT, "version": 1, "sites": [[1, i] for i in range(5)]}
        ledger, dropped = parse_ledger(many)
        assert len(ledger) == 2 and dropped == 3
        with pytest.raises(ParseError):
            parse_ledger(many, strict=True)

    @pytest.mark.parametrize("value, newer", [
        ({"format": LEDGER_FORMAT, "version": 2, "sites": [[0, 4]]}, True),
        ({"format": LEDGER_FORMAT, "version": 9}, True),
        ({"format": LEDGER_FORMAT, "version": 1, "sites": []}, False),
        ({"format": LEDGER_FORMAT, "version": 0, "sites": []}, False),
        ({"format": LEDGER_FORMAT, "version": True, "sites": []}, False),
        ({"format": LEDGER_FORMAT, "version": "2", "sites": []}, False),
        ({"format": LEDGER_FORMAT, "version": 2.0, "sites": []}, False),
        ({"format": "other", "version": 2, "sites": []}, False),
        ({"version": 2}, False), (None, False), ([], False), ("text", False), (2, False),
    ])
    def test_newer_versions_are_recognised(self, value, newer):
        assert ledger_is_newer(value) is newer

    def test_read_only_ledgers(self):
        assert Ledger().read_only is False
        frozen = Ledger({1: [2]}, read_only=True)
        assert frozen.read_only is True and frozen.sites() == [(1, 2)] and frozen == Ledger({1: [2]})
        assert parse_ledger({"format": LEDGER_FORMAT, "version": 1, "sites": []})[0].read_only is False

    def test_round_trip_fuzz(self):
        rng = random.Random(42)
        for _ in range(300):
            ledger = Ledger()
            for _ in range(rng.randrange(20)):
                ledger.add(rng.getrandbits(rng.choice((8, 32, 64))), rng.getrandbits(rng.choice((8, 32, 64))))
            assert parse_ledger(json.loads(json.dumps(ledger.to_metadata()))) == (ledger, 0)
