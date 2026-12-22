"""Plugin: report content, the rewrite commands, rewrite log, exports, messages and the new settings."""

from __future__ import annotations

import csv
import io
import json

import pytest

import binaryninja as bn
from _mlil import build
from il_rewrite import bn_adapter as adapter
from il_rewrite.core.annotate import METADATA_KEY

MENU = "IL Rewrite Rules\\"
MBA = [("assign", "r", "(a ^ b) + 2 * (a & b)"), ("assign", "s", "c - c"), ("ret", "r + s")]


def make_view(statements=None, functions=1):
    bv = bn.BinaryView(b"\x00" * 0x1000, start=0x1000)
    for index in range(functions):
        start = 0x1000 + index * 0x100
        bv.add_function(start, f"sub_{start:x}", build(statements or MBA, address=start).mlil)
    return bv


def register_activity(plugin):
    """Register the workflow so the core-created activity setting exists (as in Binary Ninja)."""
    plugin._register_workflow()


class TestSettings:
    def test_new_settings(self, plugin_env):
        schema = bn.Settings.schema
        assert schema["il_rewrite.rulesFile"]["uiSelectionAction"] == "file"
        assert schema["il_rewrite.forwardTemporaries"]["default"] is True
        assert schema["il_rewrite.analysisLevel"]["enum"] == ["mlil", "hlil"]
        bn.Settings().set_string("il_rewrite.analysisLevel", "hlil")
        bn.Settings().set_bool("il_rewrite.forwardTemporaries", False)
        config, warnings = plugin_env.read_config()
        assert config.level == "hlil" and config.forward is False and warnings == ()


class TestFindReport:
    def test_report_explains_itself(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.userRules", ["bad: ?x + ?y => ?x | ?y", "?x +"])
        bn.Settings().set_string_list("il_rewrite.packs", ["opaque_predicates", "mba_identities", "bogus"])
        bv = make_view()
        task = plugin_env.cmd_find_function(bv, bv.functions[0])
        _, markdown, text = bv.reports[0]
        assert "Report only: the MLIL was not changed." in text
        assert "9 active rule(s); 2 rule(s) rejected (see Show Active Rules)" in text
        assert "settings:1: rejected: NOT equivalent" in text and "unknown rule pack 'bogus'" in text
        assert "wrote comments at 2 address(es)" in text and task.annotated == 2
        assert "[0x1000](binaryninja://?expr=0x1000)" in markdown
        assert "[sub\\_1000](binaryninja://?expr=0x1000)" in markdown

    def test_nothing_found(self, plugin_env):
        bn.Settings().set_bool("il_rewrite.annotate", False)
        bv = make_view([("assign", "r", "a + b")])
        plugin_env.cmd_find_function(bv, bv.functions[0])
        text = bv.reports[0][2]
        assert "No expression was simplified by the 9 active rule(s)." in text
        assert "comments not written (il_rewrite.annotate is off)" in text

    def test_cancelled_runs_write_no_comments(self, plugin_env):
        bn.BackgroundTaskThread.auto_cancel_after = 2
        bv = make_view(functions=4)
        task = plugin_env.cmd_find_all(bv)
        assert task.summary.cancelled and task.annotated == 0
        assert all(func.comments == {} for func in bv.functions) and METADATA_KEY not in bv.metadata
        assert "no comments were written because the run was cancelled" in bv.reports[0][2]

    def test_functions_without_il(self, plugin_env):
        bv = make_view()
        bv.add_function(0x2000, "pending", None)
        task = plugin_env.cmd_find_all(bv)
        assert task.summary.functions_without_il == 1 and task.summary.errors == 0
        assert "1 function(s) had no MLIL (analysis not finished, skipped or failed)" in bv.reports[0][2]

    def test_hlil_command(self, plugin_env):
        bv = bn.BinaryView(b"\x00" * 16, start=0x2000)
        f = bn.HighLevelILFunction()
        x = bn.Variable("x")
        HL = bn.HighLevelILOperation
        f.current_address = 0x2000
        body = [f.expr(HL.HLIL_RET, [f.expr(HL.HLIL_XOR, f.expr(HL.HLIL_VAR, x, size=4), f.expr(HL.HLIL_VAR, x, size=4), size=4)])]
        f.root = f.expr(HL.HLIL_BLOCK, body)
        func = bv.add_function(0x2000, "h", None, hlil=f)
        task = plugin_env.cmd_find_function_hlil(bv, func)
        assert bv.reports[0][0] == "IL Rewrite Rules: h (HLIL)"
        assert [(item.before, item.after) for item in task.findings] == [("x ^ x", "0")]
        assert "Report only: the HLIL was not changed." in bv.reports[0][2]

    def test_level_setting_applies_to_find_all(self, plugin_env):
        bn.Settings().set_string("il_rewrite.analysisLevel", "hlil")
        bv = make_view()
        task = plugin_env.cmd_find_all(bv)
        assert task.summary.functions_without_il == 1  # the fake functions only have MLIL

    def test_forwarding_setting(self, plugin_env):
        bv = make_view([("assign", "t", "a & b"), ("assign", "u", "a ^ b"), ("ret", "u + t * 2")])
        task = plugin_env.cmd_find_function(bv, bv.functions[0])
        assert [item.after for item in task.findings] == ["a + b"] and task.summary.forwarded == 1
        assert "look through single-use temporaries" in bv.reports[0][2]
        bn.Settings().set_bool("il_rewrite.forwardTemporaries", False)
        assert plugin_env.cmd_find_function(bv, bv.functions[0]).findings == []

    def test_report_mentions_rewrites_already_applied(self, plugin_env):
        bv = make_view()
        func = bv.functions[0]
        plugin_env.activity_action(bn.AnalysisContext(func, func.mlil))
        plugin_env.cmd_find_function(bv, func)
        assert "had already changed 2 expression(s)" in bv.reports[0][2]


class TestRewriteCommands:
    def test_rewrite_and_restore(self, plugin_env):
        register_activity(plugin_env)
        bv = make_view()
        func = bv.functions[0]
        assert plugin_env.cmd_rewrite_function(bv, func) is True
        assert bn.Settings().get_bool(plugin_env.ACTIVITY_NAME, func) is True
        assert bn.Settings().get_bool(plugin_env.ACTIVITY_NAME) is False  # only this function
        assert func.reanalyzed == 1 and "is being reanalyzed with the active rules" in bn.MESSAGES[-1][1]
        assert plugin_env.cmd_restore_function(bv, func) is True
        assert bn.Settings().get_bool(plugin_env.ACTIVITY_NAME, func) is False and func.reanalyzed == 2
        assert "without IL rewriting" in bn.MESSAGES[-1][1]

    def test_rewrite_without_the_activity_setting(self, plugin_env):
        bv = make_view()
        func = bv.functions[0]
        assert plugin_env.cmd_rewrite_function(bv, func) is False
        title, text, icon = bn.MESSAGES[-1]
        assert "Function Analysis menu" in text and icon == bn.MessageBoxIcon.ErrorIcon and func.reanalyzed == 0
        assert plugin_env.cmd_restore_function(bv, func) is False

    def test_reanalysis_failure_is_logged(self, plugin_env):
        register_activity(plugin_env)
        bv = bn.BinaryView(b"\x00" * 16)
        func = bv.add_function(0, "f", RuntimeError("reanalyze"))
        assert plugin_env.cmd_rewrite_function(bv, func) is True
        assert any("could not start reanalysis" in text for level, text, _ in bn.LOG if level == "warn")

    def test_show_rewrites(self, plugin_env):
        register_activity(plugin_env)
        bv = make_view()
        func = bv.functions[0]
        assert plugin_env.cmd_show_rewrites(bv, func) == []
        assert "No rewrites were recorded for sub_1000" in bv.reports[-1][2]
        plugin_env.activity_action(bn.AnalysisContext(func, func.mlil))
        shown = plugin_env.cmd_show_rewrites(bv, func)
        assert [(item.address, item.before, item.after) for item in shown] == [
            (0x1000, "(a ^ b) + 2 * (a & b)", "a + b"), (0x1004, "c - c", "0")]
        assert "replaced in the MLIL" in bv.reports[-1][2]
        plugin_env.cmd_restore_function(bv, func)
        assert plugin_env.cmd_show_rewrites(bv, func) == []

    def test_activity_logs_each_change_once(self, plugin_env):
        bv = make_view()
        func = bv.functions[0]
        original = func.mlil
        for _ in range(2):
            plugin_env.activity_action(bn.AnalysisContext(func, original))
        assert sum(1 for level, text, _ in bn.LOG if level == "info" and "2 rewrite(s) in sub_1000" in text) == 1

    def test_activity_uses_the_forwarding_setting(self, plugin_env):
        bv = make_view([("assign", "t", "a & b"), ("assign", "u", "a ^ b"), ("ret", "u + t * 2")])
        func = bv.functions[0]
        context = bn.AnalysisContext(func, func.mlil)
        plugin_env.activity_action(context)
        assert context.mlil.text()[-1] == "return a + b"

    def test_reanalyze_with_current_rules(self, plugin_env):
        bv = make_view()
        plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert plugin_env.cmd_reanalyze(bv) is True
        assert len(plugin_env.CACHE) == 0 and bv.reanalyzed == 1 and "reloaded" in bn.MESSAGES[-1][1]

        class Broken(bn.BinaryView):
            def reanalyze(self):
                raise RuntimeError("busy")

        assert plugin_env.cmd_reanalyze(Broken(b"")) is False
        assert "Reanalyze All Functions" in bn.MESSAGES[-1][1]


class TestRewriteLog:
    def test_bounds_and_keys(self, plugin_env):
        log = plugin_env.RewriteLog()
        bv = make_view()
        assert log.record(bv, 0x1000, [(1, "a", "b", ("r",))]) is True
        assert log.record(bv, 0x1000, [(1, "a", "b", ("r",))]) is False
        assert log.count(bv, [0x1000, 0x2000]) == 1
        assert log.record(bv, 0x1000, []) is True and log.entries(bv, 0x1000) == ()
        assert log.record(bv, 0x1000, []) is False
        small = plugin_env.RewriteLog()
        small.MAX_FUNCTIONS = 2
        for start in range(3):
            small.record(bv, start, [(start, "x", "y", ())])
        assert small.entries(bv, 0) == () and small.entries(bv, 2)

    def test_view_keys(self, plugin_env):
        bv = make_view()
        assert plugin_env._view_key(bv) == ("session", bv.file.session_id)

        class NoSession:
            class file:
                filename = "a.bin"
                session_id = None

        assert plugin_env._view_key(NoSession()) == ("file", "a.bin")
        marker = object()
        assert plugin_env._view_key(marker) == ("object", id(marker))

    def test_last_findings_limit(self, plugin_env):
        store = plugin_env._LastFindings()
        views = [make_view() for _ in range(store.LIMIT + 1)]
        for view in views:
            store.store(view, "t", ())
        assert store.get(views[0]) is None and store.get(views[-1]) == ("t", ())


class TestTestRule:
    def test_on_current_function(self, plugin_env):
        bn.queue_response("text_line", b"t2: ?x ^ ?x => 0")
        bv = make_view([("assign", "r", "a ^ a")], functions=2)
        task = plugin_env.cmd_test_rule_function(bv, bv.functions[1])
        assert [item.function for item in task.simplify.findings] == ["sub_1100"]
        assert bv.reports[0][0] == "IL Rewrite Rules: test of t2 in sub_1100"
        assert task.verify.finished and task.simplify.finished
        assert bn.PROMPTS[0] == ("text_line", plugin_env.TEST_RULE_PROMPT) and "=>" in bn.PROMPTS[0][1]

    def test_failing_rule_still_lists_matches_with_a_warning(self, plugin_env):
        bn.queue_response("text_line", b"wrong: ?x + ?y => ?x | ?y")
        bv = make_view([("assign", "r", "a + b")])
        task = plugin_env.cmd_test_rule(bv)
        text = bv.reports[0][2]
        assert "FAIL: this rule is NOT sound" in text and text.index("FAIL") < text.index("a | b")
        assert [item.after for item in task.simplify.findings] == ["a | b"]

    def test_constant_folding_does_not_pose_as_the_rule(self, plugin_env):
        bn.queue_response("text_line", b"t3: ?x ^ ?x => 0")
        bv = make_view([("assign", "r", "2 + 3")])
        task = plugin_env.cmd_test_rule(bv)
        assert task.simplify.findings == []

    def test_function_variant_without_input(self, plugin_env):
        bv = make_view()
        assert plugin_env.cmd_test_rule_function(bv, bv.functions[0]) is None


class TestExportRules:
    def test_user_rules_by_default(self, plugin_env, tmp_path):
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        path = tmp_path / "mine.rules"
        bn.queue_response("choice", 0)
        bn.queue_response("save_filename", str(path))
        assert plugin_env.cmd_export_rules(make_view()).result == str(path)
        text = path.read_text(encoding="utf-8")
        assert "mine: ?x * 1 => ?x" in text and "opaque_predicates" not in text
        assert "Exported 1 rule(s)" in bn.MESSAGES[-1][1] and "il_rewrite.rulesFile" in bn.MESSAGES[-1][1]
        assert ("choice_options", " | ".join(plugin_env._EXPORT_CHOICES)) in bn.PROMPTS

    def test_all_rules_round_trip_without_problems(self, plugin_env, tmp_path):
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        path = tmp_path / "all.rules"
        bn.queue_response("choice", 1)
        bn.queue_response("save_filename", str(path))
        plugin_env.cmd_export_rules(make_view())
        text = path.read_text(encoding="utf-8")
        assert "opaque_predicates.xor_self:" in text and "they are skipped while their pack is on" in text
        bn.Settings().set_string_list("il_rewrite.userRules", [])
        bn.Settings().set_string("il_rewrite.rulesFile", str(path))
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert compiled.rule_set.issues == () and compiled.rule_set.duplicates == 9
        assert "mine" in [rule.name for rule in compiled.rule_set.rules]

    def test_choice_cancelled(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        assert plugin_env.cmd_export_rules(make_view()).result is None

    def test_only_user_rules_skip_the_question(self, plugin_env, tmp_path):
        bn.Settings().set_string_list("il_rewrite.packs", [])
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        bn.queue_response("save_filename", str(tmp_path / "x.rules"))
        assert plugin_env.cmd_export_rules(make_view()).result is not None
        assert not any(kind == "choice" for kind, _ in bn.PROMPTS)


class TestExportFindings:
    def test_nothing_yet(self, plugin_env):
        assert plugin_env.cmd_export_findings(make_view()) is None
        assert "no findings to export" in bn.MESSAGES[-1][1]

    @pytest.mark.parametrize("name", ["f.csv", "f.json", "f.txt"])
    def test_formats(self, plugin_env, tmp_path, name):
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        path = tmp_path / name
        bn.queue_response("save_filename", str(path))
        assert plugin_env.cmd_export_findings(bv).result == str(path)
        text = path.read_text(encoding="utf-8")
        if name.endswith(".json"):
            assert [row["after"] for row in json.loads(text)] == ["a + b", "0"]
        else:
            rows = list(csv.reader(io.StringIO(text)))
            assert rows[1][4] == "a + b" and len(rows) == 3
        assert "Exported 2 finding(s)" in bn.MESSAGES[-1][1]

    def test_cancel_and_failure(self, plugin_env, tmp_path):
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        assert plugin_env.cmd_export_findings(bv) is None
        bn.queue_response("save_filename", str(tmp_path / "missing" / "f.csv"))
        assert plugin_env.cmd_export_findings(bv).result is None
        assert "cannot write" in bn.MESSAGES[-1][1]


class TestRemoveComments:
    def test_messages(self, plugin_env):
        bv = make_view()
        assert plugin_env.cmd_clear_annotations(bv).result == 0
        assert bn.MESSAGES[-1][1] == "No IL Rewrite comments were found."
        plugin_env.cmd_find_function(bv, bv.functions[0])
        assert plugin_env.cmd_clear_annotations(bv).result == 2
        assert "Removed IL Rewrite comments at 2 address(es)" in bn.MESSAGES[-1][1]

    def test_message_box_failure_still_logs(self, plugin_env, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("no UI")

        monkeypatch.setattr(bn, "show_message_box", broken)
        plugin_env.cmd_clear_annotations(make_view())
        assert any("No IL Rewrite comments" in text for level, text, _ in bn.LOG if level == "info")


class TestShowRules:
    def test_blocked_uses_are_listed(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.userRules", ["wide: ?x & 0xffffffffffffffff => ?x"])
        config = plugin_env.read_config()[0]
        compiled = plugin_env.CACHE.get(config)
        rule = next(rule for rule in compiled.rule_set.rules if rule.name == "wide")
        assert compiled.guard.allows(rule, 0, 128, ()) is False
        assert compiled.blocked()[0].startswith("wide at 128 bits: NOT equivalent")
        bv = make_view()
        plugin_env.cmd_show_rules(bv)
        _, markdown, text = bv.reports[-1]
        assert "## Blocked uses" in markdown and "- wide at 128 bits: NOT equivalent" in text
        bn.Settings().set_string_list("il_rewrite.userRules", ["sx8: sx(?x) ^ sx(?x) => 0"])
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        sx = next(rule for rule in compiled.rule_set.rules if rule.name == "sx8")
        assert not compiled.guard.allows(sx, 0, 32, (0, 0))
        assert "(operand widths 0, 0)" in compiled.blocked()[0]

    def test_blocked_helper_without_guard(self, plugin_env):
        compiled = plugin_env.CompiledRules(plugin_env.build_rule_set([]), plugin_env.RewriteEngine([]))
        assert compiled.blocked() == () and compiled.blocked_dropped() == 0

    def test_blocked_uses_past_the_cap_are_counted_and_logged(self, plugin_env, monkeypatch):
        from il_rewrite.core import guard as guard_module

        monkeypatch.setattr(guard_module, "_MAX_BLOCKED", 1)
        bn.Settings().set_string_list("il_rewrite.userRules", ["sx16: sx(?x) ^ sx(?x) => 0"])
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        sx = next(rule for rule in compiled.rule_set.rules if rule.name == "sx16")
        for slots in ((0, 0), (8, 0), (16, 0)):
            assert not compiled.guard.allows(sx, 0, 32, slots)
        assert len(compiled.blocked()) == 1 and compiled.blocked_dropped() == 2
        bv = make_view()
        plugin_env.cmd_show_rules(bv)
        _, markdown, text = bv.reports[-1]
        assert "At least 2 more use(s) were blocked (not listed)." in markdown
        assert "At least 2 more use(s) were blocked (not listed)." in text
        assert any("at least 2 more blocked rule use(s)" in message for level, message, _ in bn.LOG if level == "warn")


def test_adapter_rewrite_log_entries_match_the_report_format(plugin_env):
    bv = make_view()
    func = bv.functions[0]
    context = bn.AnalysisContext(func, func.mlil)
    rewriter = adapter.rewrite_mlil(context, plugin_env.CACHE.get(plugin_env.read_config()[0]).engine)
    assert all(len(entry) == 4 for entry in rewriter.log)


class TestStatementRulesThroughTheGuard:
    def test_store_call_and_phi_rules_fire_with_verification_on(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.packs", [])
        bn.Settings().set_string_list("il_rewrite.userRules", [
            "st: [?a].d = ?x ^ ?x => [?a].d = 0",
            "cl: call(?f, ?x ^ ?x) => call(?f, 0)",
            "same: phi(?a, ?a) => ?a",
        ])
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert compiled.rule_set.issues == () and len(compiled.rule_set.entries) == 3
        b = build([("store", "p + 8", "q ^ q"), ("call", "f", "k ^ k")])
        ssa = b.mlil.ssa_form
        x = bn.Variable("x", width=4)
        ssa.set_current_address(0x1100)
        ssa.append(ssa.var_phi(bn.SSAVariable(x, 3), [bn.SSAVariable(x, 1), bn.SSAVariable(x, 1)]))
        bv = bn.BinaryView(b"\x00" * 0x200, start=0x1000)
        func = bv.add_function(0x1000, "f", b.mlil)
        task = plugin_env.cmd_find_function(bv, func)
        assert [(item.before, item.after) for item in task.findings] == [
            ("[p + 8].d = q ^ q", "[p + 8].d = 0"), ("call(f, k ^ k)", "call(f, 0)"), ("phi(x, x)", "x")]
        assert compiled.blocked() == ()
        context = bn.AnalysisContext(func, b.mlil)
        plugin_env.activity_action(context)
        assert context.mlil.text() == ["[p + 8].d = 0", "result = f(0)"]
