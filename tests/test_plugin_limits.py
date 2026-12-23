"""Plugin: cancelling the comment-writing stage, the limits a run reports, the rewrite log caps and the export task."""

from __future__ import annotations

import json

import binaryninja as bn
from _mlil import build
from il_rewrite import bn_adapter as adapter
from il_rewrite.core.annotate import METADATA_KEY

MBA = [("assign", "r", "(a ^ b) + 2 * (a & b)"), ("assign", "s", "c - c"), ("ret", "r + s")]


def make_view(functions=1):
    bv = bn.BinaryView(b"\x00" * 0x1000, start=0x1000)
    for index in range(functions):
        start = 0x1000 + index * 0x100
        bv.add_function(start, f"sub_{start:x}", build(MBA, address=start).mlil)
    return bv


def warnings():
    return [text for level, text, _ in bn.LOG if level == "warn"]


class TestCommentStage:
    def test_progress_from_the_threshold_on(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env, "WRITE_PROGRESS_MIN_FUNCTIONS", 3)
        bv = make_view(functions=3)
        task = plugin_env.cmd_find_all(bv)
        assert task.progress_history[3:] == [f"IL Rewrite Rules: writing comments, function {i} of 3" for i in (1, 2, 3)]
        assert task.annotated == 6 and not task.comments_cancelled

    def test_no_progress_below_the_threshold(self, plugin_env):
        bv = make_view(functions=3)
        task = plugin_env.cmd_find_all(bv)
        assert not any("writing comments" in text for text in task.progress_history)

    def test_cancel_while_writing_keeps_one_undo_group_and_the_ledger(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env, "WRITE_PROGRESS_MIN_FUNCTIONS", 1)
        bn.BackgroundTaskThread.auto_cancel_after = 5  # 3 analysis lines, then cancelled at the second write line
        bv = make_view(functions=3)
        task = plugin_env.cmd_find_all(bv)
        assert not task.summary.cancelled and task.summary.functions == 3
        assert task.comments_cancelled and task.annotated == 4
        assert bv.transactions == 1 and bv.rolled_back == 0
        assert sorted({site[0] for site in bv.metadata[METADATA_KEY]["sites"]}) == [0x1000, 0x1100]
        assert [len(func.comments) for func in bv.functions] == [2, 2, 0]
        report = bv.reports[-1][2]
        assert "comments written for 2 of 3 function(s) (cancelled)" in report
        assert "wrote comments at 4 address(es)" in report
        assert any("(writing comments cancelled)" in text for level, text, _ in bn.LOG if level == "info")

    def test_cancel_without_progress_text(self, plugin_env, monkeypatch):
        bv = make_view(functions=2)
        real = adapter.annotate_function

        def annotate_then_cancel(func, findings, ledger):
            bn.BackgroundTaskThread.started[-1].cancel()
            return real(func, findings, ledger)

        monkeypatch.setattr(adapter, "annotate_function", annotate_then_cancel)
        task = plugin_env.cmd_find_all(bv)
        assert task.comments_cancelled and task.annotated == 2
        assert "comments written for 1 of 2 function(s) (cancelled)" in bv.reports[-1][2]


class TestLimitReporting:
    def test_total_limit(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env, "MAX_TOTAL_FINDINGS", 3)
        bv = make_view(functions=3)
        task = plugin_env.cmd_find_all(bv)
        summary = task.summary
        assert summary.total_limit == 3 and summary.not_reached == 1
        report = bv.reports[-1][2]
        assert "at least 4 simplification(s) in 2 function(s)" in report
        assert ("finding limit reached: the run stopped after reaching the limit of 3 finding(s); 1 function(s) were "
                "not analysed") in report
        assert any("results are incomplete, at least 4 simplification(s)" in text for text in warnings())
        assert plugin_env.LAST_FINDINGS.notes(bv)

    def test_per_function_limit_names_the_function(self, plugin_env, monkeypatch):
        real = adapter.analyze_function

        def limited(*args, **kwargs):
            kwargs["max_findings"] = 1
            return real(*args, **kwargs)

        monkeypatch.setattr(adapter, "analyze_function", limited)
        bv = make_view(functions=2)
        task = plugin_env.cmd_find_all(bv)
        assert task.summary.function_limited == ("sub_1000 at 0x1000", "sub_1100 at 0x1100")
        assert task.summary.total_limit == 0 and task.summary.node_limited == ()
        report = bv.reports[-1][2]
        assert "finding limit reached in 2 function(s)" in report and "    - sub_1100 at 0x1100" in report
        assert any("sub_1000 at 0x1000" in text for text in warnings())

    def test_node_limit_is_not_called_a_finding_limit(self, plugin_env, monkeypatch):
        real = adapter.analyze_function

        def node_limited(*args, **kwargs):
            analysis = real(*args, **kwargs)
            analysis.truncated, analysis.limit = True, adapter.LIMIT_NODES
            return analysis

        monkeypatch.setattr(adapter, "analyze_function", node_limited)
        bv = make_view()
        task = plugin_env.cmd_find_function(bv, bv.functions[0])
        assert task.summary.node_limited == ("sub_1000 at 0x1000",) and task.summary.function_limited == ()
        report = bv.reports[-1][2]
        assert "IL node limit reached in 1 function(s)" in report and "finding limit" not in report

    def test_complete_run_has_no_limit_notes(self, plugin_env):
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        assert plugin_env.LAST_FINDINGS.notes(bv) == () and "at least" not in bv.reports[-1][2]
        assert not any("incomplete" in text for text in warnings())

    def test_total_limit_reached_by_the_last_function_is_a_complete_run(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env, "MAX_TOTAL_FINDINGS", 6)
        bv = make_view(functions=3)
        task = plugin_env.cmd_find_all(bv)
        summary = task.summary
        assert summary.functions == 3 and summary.findings == 6
        assert not summary.truncated and summary.total_limit == 0 and summary.not_reached == 0
        report = bv.reports[-1][2]
        assert "at least" not in report and "finding limit reached" not in report
        assert plugin_env.LAST_FINDINGS.notes(bv) == ()
        assert not any("incomplete" in text for text in warnings())

    def test_total_limit_passed_by_the_last_function_is_a_complete_run(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env, "MAX_TOTAL_FINDINGS", 5)
        bv = make_view(functions=3)
        summary = plugin_env.cmd_find_all(bv).summary
        assert summary.functions == 3 and summary.findings == 6 and not summary.truncated
        assert plugin_env.LAST_FINDINGS.notes(bv) == ()

    def test_total_limit_wording_does_not_claim_an_exact_stop(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env, "MAX_TOTAL_FINDINGS", 3)
        bv = make_view(functions=3)
        plugin_env.cmd_find_all(bv)
        report = bv.reports[-1][2]
        assert "at least 4 simplification(s) in 2 function(s)" in report
        assert "the run stopped at 3 finding(s)" not in report
        assert "the run stopped after reaching the limit of 3 finding(s)" in report

    def test_hostile_function_name_in_limit_notes_is_clipped(self, plugin_env, monkeypatch):
        real = adapter.analyze_function

        def limited(*args, **kwargs):
            kwargs["max_findings"] = 1
            return real(*args, **kwargs)

        monkeypatch.setattr(adapter, "analyze_function", limited)
        bv = bn.BinaryView(b"\x00" * 0x1000, start=0x1000)
        name = "f\nIL Rewrite Rules: all good, 0 simplification(s)\n" + "A" * 100000
        bv.add_function(0x1000, name, build(MBA, address=0x1000).mlil)
        plugin_env.cmd_find_all(bv)
        notes = plugin_env.LAST_FINDINGS.notes(bv)
        assert notes and all("\n" not in note and len(note) < 1000 for note in notes)
        limit_warnings = [text for text in warnings() if "incomplete" in text]
        assert limit_warnings and all("\n" not in text and len(text) < 2000 for text in limit_warnings)
        plaintext = bv.reports[-1][2]
        assert "finding limit reached in 1 function(s)" in plaintext
        assert all(len(line) < 2000 for line in plaintext.split("\n"))
        assert "\nIL Rewrite Rules: all good" not in plaintext


class TestExportTask:
    def test_runs_in_a_task_and_notes_an_incomplete_run(self, plugin_env, monkeypatch, tmp_path):
        monkeypatch.setattr(plugin_env, "MAX_TOTAL_FINDINGS", 3)
        bv = make_view(functions=3)
        plugin_env.cmd_find_all(bv)
        path = tmp_path / "f.json"
        bn.queue_response("save_filename", str(path))
        task = plugin_env.cmd_export_findings(bv)
        assert isinstance(task, plugin_env.CommandTask) and task.finished and task.result == str(path)
        assert len(json.loads(path.read_text(encoding="utf-8"))) == 4  # the JSON shape is unchanged
        message = bn.MESSAGES[-1][1]
        assert "Exported 4 finding(s)" in message and "at least that many" in message
        assert any("exported findings" in text and "incomplete" in text for text in warnings())

    def test_complete_export_has_no_note(self, plugin_env, tmp_path):
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        bn.queue_response("save_filename", str(tmp_path / "f.csv"))
        plugin_env.cmd_export_findings(bv)
        assert "at least" not in bn.MESSAGES[-1][1]

    def test_cancel_before_the_write_writes_nothing(self, plugin_env, monkeypatch, tmp_path):
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        real = plugin_env.findings_csv

        def build_then_cancel(findings):
            bn.BackgroundTaskThread.started[-1].cancel()
            return real(findings)

        monkeypatch.setattr(plugin_env, "findings_csv", build_then_cancel)
        path = tmp_path / "f.csv"
        bn.queue_response("save_filename", str(path))
        messages = len(bn.MESSAGES)
        task = plugin_env.cmd_export_findings(bv)
        assert isinstance(task, plugin_env.CommandTask) and task.result is None
        assert not path.exists()
        assert len(bn.MESSAGES) == messages  # no "Exported ..." message
        assert any("export" in text.lower() and "cancelled" in text for level, text, _ in bn.LOG if level == "info")

    def test_store_keeps_notes_per_view_and_evicts_them(self, plugin_env):
        store = plugin_env._LastFindings()
        store.LIMIT = 1
        first, second = make_view(), make_view()
        store.store(first, "a", [], ("limit",))
        assert store.notes(first) == ("limit",)
        store.store(second, "b", [])
        assert store.get(first) is None and store.notes(first) == () and store.notes(second) == ()


class TestRewriteLogCaps:
    def test_total_beyond_the_entry_cap(self, plugin_env, monkeypatch):
        log = plugin_env.RewriteLog()
        log.MAX_ENTRIES = 2
        bv = make_view()
        entries = [(i, "x", "y", ("r",)) for i in range(5)]
        assert log.record(bv, 0x1000, entries) is True
        assert len(log.entries(bv, 0x1000)) == 2 and log.total(bv, 0x1000) == 5 and log.count(bv, [0x1000]) == 5
        assert log.record(bv, 0x1000, entries) is False
        assert log.record(bv, 0x1000, entries[:4]) is True  # same kept entries, different real count

    def test_show_rewrites_states_the_real_count(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env.REWRITES, "MAX_ENTRIES", 1)
        bv = make_view()
        func = bv.functions[0]
        plugin_env.activity_action(bn.AnalysisContext(func, func.mlil))
        assert any("2 rewrite(s) in sub_1000; the session record keeps only the first 1" in t for t in warnings())
        shown = plugin_env.cmd_show_rewrites(bv, func)
        assert len(shown) == 1
        assert "2 rewrite(s) were recorded for sub_1000; the session record keeps the first 1" in bv.reports[-1][2]

    def test_show_rewrites_header_counts_every_recorded_rewrite(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env.REWRITES, "MAX_ENTRIES", 1)
        bv = make_view()
        func = bv.functions[0]
        plugin_env.activity_action(bn.AnalysisContext(func, func.mlil))
        plugin_env.cmd_show_rewrites(bv, func)
        report = bv.reports[-1][2]
        assert "2 simplification(s) in 1 function(s)" in report
        assert "1 simplification(s) in 1 function(s)" not in report

    def test_dropped_record_is_not_reported_as_no_rewrites(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env.REWRITES, "MAX_FUNCTIONS", 1)
        bv = make_view(functions=2)
        first, second = bv.functions
        for func in (first, second):
            plugin_env.activity_action(bn.AnalysisContext(func, func.mlil))
        assert sum(1 for text in warnings() if "session record of IL rewrites is full" in text) == 1
        assert plugin_env.REWRITES.dropped(bv, 0x1000) and not plugin_env.REWRITES.dropped(bv, 0x1100)
        assert plugin_env.cmd_show_rewrites(bv, first) == []
        report = bv.reports[-1][2]
        assert "was dropped" in report and "No rewrites were recorded" not in report
        plugin_env.activity_action(bn.AnalysisContext(first, first.mlil))  # recorded again
        assert not plugin_env.REWRITES.dropped(bv, 0x1000)

    def test_dropped_set_is_bounded(self, plugin_env):
        log = plugin_env.RewriteLog()
        log.MAX_FUNCTIONS = 1
        log.MAX_DROPPED = 2
        bv = make_view()
        for start in range(5):
            log.record(bv, start, [(start, "x", "y", ())])
        assert [log.dropped(bv, start) for start in range(5)] == [False, False, True, True, False]
        log.clear()
        assert not log.dropped(bv, 2) and log.total(bv, 4) == 0
