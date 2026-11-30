from __future__ import annotations

import json
import os

import pytest

import binaryninja as bn
from _mlil import build
from il_rewrite import bn_adapter as adapter
from il_rewrite.core.annotate import METADATA_KEY, TAG

MENU = "IL Rewrite Rules\\"


def make_view(statements=None, functions=1):
    bv = bn.BinaryView(b"\x00" * 0x1000, start=0x1000)
    for index in range(functions):
        start = 0x1000 + index * 0x100
        body = statements or [("assign", "r", "(a ^ b) + 2 * (a & b)"), ("assign", "s", "c - c"), ("ret", "r + s")]
        bv.add_function(start, f"sub_{start:x}", build(body, address=start).mlil)
    return bv


def report_texts(bv):
    return [title for title, _, _ in bv.reports]


class TestSettings:
    def test_schema_is_valid(self, plugin_env):
        assert bn.Settings.rejected == []
        assert bn.Settings.groups == {"ilRewrite": "IL Rewrite Rules"}
        assert set(bn.Settings.schema) == {key for key, _ in plugin_env.SETTINGS}
        assert bn.Settings.schema["ilRewrite.packs"]["default"] == ["opaque_predicates", "mba_identities"]

    def test_read_config(self, plugin_env):
        config, warnings = plugin_env.read_config()
        assert config.packs == ("opaque_predicates", "mba_identities") and warnings == ()
        settings = bn.Settings()
        settings.set_string_list("ilRewrite.packs", ["algebraic", "bogus"])
        settings.set_integer("ilRewrite.verifySamples", 5)
        settings.set_bool("ilRewrite.annotate", False)
        config, warnings = plugin_env.read_config()
        assert config.packs == ("algebraic",) and config.samples == 100 and not config.annotate
        assert len(warnings) == 2

    def test_resource_scope(self, plugin_env):
        bv = make_view()
        bn.Settings().set_string_list("ilRewrite.packs", ["algebraic"], bv)
        assert plugin_env.read_config(bv)[0].packs == ("algebraic",)
        assert plugin_env.read_config()[0].packs == ("opaque_predicates", "mba_identities")

    def test_unreadable_setting_falls_back(self, plugin_env, monkeypatch):
        def broken(self, key, resource=None, scope=None):
            raise RuntimeError("settings backend failed")

        monkeypatch.setattr(bn.Settings, "get_bool", broken)
        config, _ = plugin_env.read_config()
        assert config.verify is True and config.annotate is True


class TestRuleCache:
    def test_compiles_once_per_configuration(self, plugin_env, monkeypatch):
        calls = []
        original = plugin_env.compile_rules

        def counting(config):
            calls.append(config)
            return original(config)

        monkeypatch.setattr(plugin_env, "compile_rules", counting)
        config, _ = plugin_env.read_config()
        first = plugin_env.CACHE.get(config)
        assert plugin_env.CACHE.get(config) is first and len(calls) == 1
        bn.Settings().set_string_list("ilRewrite.userRules", ["mine: ?x * 1 => ?x"])
        second = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert second is not first and len(calls) == 2
        assert "mine" in [rule.name for rule in second.rule_set.rules]
        assert len(plugin_env.CACHE) == 2
        plugin_env.CACHE.clear()
        assert len(plugin_env.CACHE) == 0

    def test_eviction(self, plugin_env):
        for samples in range(100, 100 + plugin_env.RuleCache.LIMIT + 3):
            bn.Settings().set_integer("ilRewrite.verifySamples", samples)
            plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert len(plugin_env.CACHE) == plugin_env.RuleCache.LIMIT

    def test_rules_file(self, plugin_env, tmp_path):
        path = tmp_path / "my.rules"
        path.write_text("file_rule: (?x | ?y) - (?x & ?y) => ?x ^ ?y\nbroken: ?x +\nwrong: ?x + ?y => ?x | ?y\n", encoding="utf-8")
        bn.Settings().set_string("ilRewrite.rulesFile", str(path))
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert "file_rule" in [rule.name for rule in compiled.rule_set.rules]
        assert [issue.line for issue in compiled.rule_set.issues] == [2, 3]
        assert sum(1 for level, text, _ in bn.LOG if level == "warn" and "file:" in text) == 2
        os.utime(path, (1, 1))
        path.write_text("other: ?x ^ ?x => 0\n", encoding="utf-8")
        recompiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert "other" in [rule.name for rule in recompiled.rule_set.rules]

    def test_missing_rules_file(self, plugin_env, tmp_path):
        bn.Settings().set_string("ilRewrite.rulesFile", str(tmp_path / "missing.rules"))
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert compiled.warnings and "cannot read" in compiled.warnings[0]
        assert compiled.engine.rules


class TestSimplify:
    def test_current_function(self, plugin_env):
        bv = make_view()
        func = bv.functions[0]
        func.set_comment_at(0x1000, "analyst note")
        task = plugin_env.cmd_find_function(bv, func)
        assert task.finished and len(task.findings) == 2
        assert report_texts(bv) == ["IL Rewrite Rules: sub_1000"]
        _, markdown, plaintext = bv.reports[0]
        assert "`(a ^ b) + 2 * (a & b)` | `a + b`" in markdown and "a + b" in plaintext
        assert func.comments[0x1000].startswith("analyst note\n" + TAG)
        assert bv.metadata[METADATA_KEY]["sites"] == [[0x1000, 0x1000], [0x1000, 0x1004]]
        assert bv.transactions == 1
        assert task.summary.functions == 1 and task.summary.findings == 2

    def test_annotation_can_be_disabled(self, plugin_env):
        bn.Settings().set_bool("ilRewrite.annotate", False)
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        assert bv.functions[0].comments == {} and METADATA_KEY not in bv.metadata and bv.transactions == 0

    def test_all_functions(self, plugin_env):
        bv = make_view(functions=3)
        task = plugin_env.cmd_find_all(bv)
        assert len(task.findings) == 6 and task.summary.functions == 3
        assert task.progress_history == [f"IL Rewrite Rules: function {i} of 3" for i in (1, 2, 3)]
        assert sum(len(func.comments) for func in bv.functions) == 6
        assert any("6 simplification(s) in 3 function(s)" in text for level, text, _ in bn.LOG if level == "info")

    def test_cancellation(self, plugin_env):
        bn.BackgroundTaskThread.auto_cancel_after = 2
        bv = make_view(functions=4)
        task = plugin_env.cmd_find_all(bv)
        assert task.summary.cancelled and task.summary.functions < 4
        assert "cancelled" in bv.reports[0][2]

    def test_finding_limit(self, plugin_env, monkeypatch):
        monkeypatch.setattr(plugin_env, "MAX_TOTAL_FINDINGS", 3)
        bv = make_view(functions=3)
        task = plugin_env.cmd_find_all(bv)
        assert task.summary.truncated and task.summary.functions == 2

    def test_errors_are_logged(self, plugin_env, monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("analysis exploded")

        monkeypatch.setattr(adapter, "analyze_function", explode)
        bv = make_view()
        task = plugin_env.cmd_find_function(bv, bv.functions[0])
        assert task.finished and bv.reports == []
        assert any("analysis exploded" in text for level, text, _ in bn.LOG if level == "error")

    def test_report_falls_back_to_the_log(self, plugin_env):
        class NoReports(bn.BinaryView):
            def show_markdown_report(self, title, contents, plaintext=""):
                raise RuntimeError("headless")

        bv = NoReports(b"\x00" * 16, start=0x1000)
        bv.add_function(0x1000, "f", build([("assign", "r", "a ^ a")]).mlil)
        plugin_env.cmd_find_all(bv)
        assert any("1 simplification(s)" in text for level, text, _ in bn.LOG if level == "info")

    def test_settings_warnings_are_logged(self, plugin_env):
        bn.Settings().set_string_list("ilRewrite.packs", ["bogus"])
        plugin_env.cmd_find_all(make_view())
        assert any("unknown rule pack" in text for level, text, _ in bn.LOG if level == "warn")


class TestOtherCommands:
    def test_verify(self, plugin_env):
        bv = make_view()
        task = plugin_env.cmd_verify_rules(bv)
        assert len(task.results) == 9
        _, markdown, _ = bv.reports[0]
        assert "9 rule(s) checked, 0 failed." in markdown

    def test_verify_reports_failures_of_unverified_rules(self, plugin_env):
        bn.Settings().set_bool("ilRewrite.verifyUserRules", False)
        bn.Settings().set_string_list("ilRewrite.userRules", ["bad: ?x + ?y => ?x | ?y"])
        bv = make_view()
        plugin_env.cmd_verify_rules(bv)
        assert "1 failed" in bv.reports[0][1] and "[FAIL] bad" in bv.reports[0][2]

    def test_verify_cancellation_and_errors(self, plugin_env, monkeypatch):
        bn.BackgroundTaskThread.auto_cancel_after = 1
        bv = make_view()
        task = plugin_env.cmd_verify_rules(bv)
        assert len(task.results) == 1
        monkeypatch.setattr(plugin_env, "verify_rule_widths", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("v")))
        bn.BackgroundTaskThread.auto_cancel_after = None
        plugin_env.cmd_verify_rules(bv)
        assert any("rule verification failed" in text for level, text, _ in bn.LOG if level == "error")

    def test_show_rules(self, plugin_env):
        bn.Settings().set_string_list("ilRewrite.packs", ["opaque_predicates", "bogus"])
        bn.Settings().set_string_list("ilRewrite.userRules", ["?x +"])
        bv = make_view()
        compiled = plugin_env.cmd_show_rules(bv)
        title, markdown, plaintext = bv.reports[0]
        assert title == "IL Rewrite Rules: active rules" and len(compiled.rule_set.rules) == 7
        assert "## Problems" in markdown and "## Settings" in markdown and "unknown rule pack" in plaintext

    @pytest.mark.parametrize("answer", [b"t1: (?x | ?y) - (?x ^ ?y) => ?x & ?y", "t1: (?x | ?y) - (?x ^ ?y) => ?x & ?y"])
    def test_test_rule(self, plugin_env, answer):
        bn.queue_response("text_line", answer)
        bv = make_view([("assign", "r", "(p | q) - (p ^ q)")])
        task = plugin_env.cmd_test_rule(bv)
        assert task.verify.results[0][0] == "t1"
        assert task.simplify.findings[0].after == "p & q"
        assert report_texts(bv) == ["IL Rewrite Rules: test of t1"]  # verdict and matches in one report
        assert "Verification pass" in bv.reports[0][1] and "`p & q`" in bv.reports[0][1]
        assert bv.functions[0].comments == {} and METADATA_KEY not in bv.metadata

    @pytest.mark.parametrize("answer", [None, b"", "   ", 5])
    def test_test_rule_without_input(self, plugin_env, answer):
        if answer is not None:
            bn.queue_response("text_line", answer)
        assert plugin_env.cmd_test_rule(make_view()) is None

    def test_test_rule_with_invalid_input(self, plugin_env):
        bn.queue_response("text_line", b"?x + => 1")
        assert plugin_env.cmd_test_rule(make_view()) is None
        title, text, icon = bn.MESSAGES[0]
        assert "Invalid rule" in text and icon == bn.MessageBoxIcon.ErrorIcon

    def test_test_rule_failure_is_logged(self, plugin_env, monkeypatch):
        bn.queue_response("text_line", b"?x ^ ?x => 0")
        monkeypatch.setattr(plugin_env, "VerifyTask", None)
        plugin_env.cmd_test_rule(make_view())
        assert any("rule test failed" in text for level, text, _ in bn.LOG if level == "error")

    def test_export(self, plugin_env, tmp_path):
        path = tmp_path / "export.rules"
        bn.queue_response("save_filename", str(path))
        assert plugin_env.cmd_export_rules(make_view()) == str(path)
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# IL Rewrite Rules rules (exported)\n") and "opaque_predicates.xor_self:" in text
        bn.queue_response("save_filename", str(path).encode("utf-8"))
        assert plugin_env.cmd_export_rules(make_view()) == str(path)

    @pytest.mark.parametrize("answer", [None, "", 5])
    def test_export_cancelled(self, plugin_env, answer):
        if answer is not None:
            bn.queue_response("save_filename", answer)
        assert plugin_env.cmd_export_rules(make_view()) is None

    def test_export_failure(self, plugin_env, tmp_path):
        bn.queue_response("save_filename", str(tmp_path / "missing" / "x.rules"))
        assert plugin_env.cmd_export_rules(make_view()) is None
        assert "cannot write" in bn.MESSAGES[0][1]

    def test_clear(self, plugin_env):
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        assert plugin_env.cmd_clear_annotations(bv) == 2
        assert bv.functions[0].comments == {} and bv.transactions == 2


class TestWorkflow:
    def test_registration(self, plugin_env):
        assert plugin_env._register_workflow() == ["core.function.metaAnalysis", "core.function.objectiveC"]
        for name in ("core.function.metaAnalysis", "core.function.objectiveC"):
            workflow = bn.Workflow._registry[name]
            order = workflow.order
            assert order.index(plugin_env.ACTIVITY_NAME) == order.index("core.function.generateMediumLevelIL") + 1
            activity = workflow.activities[plugin_env.ACTIVITY_NAME]
            config = json.loads(activity.configuration)
            assert config["eligibility"] == {"auto": {"default": False}}
            assert activity.action is plugin_env.activity_action

    def test_missing_pieces(self, plugin_env, monkeypatch):
        del bn.Workflow._registry["core.function.objectiveC"]
        bn.Workflow._registry["core.function.metaAnalysis"].order.remove("core.function.generateMediumLevelIL")
        assert plugin_env._register_workflow() == []
        assert any("has no core.function.generateMediumLevelIL" in text for level, text, _ in bn.LOG if level == "warn")

    def test_register_refused(self, plugin_env):
        bn.Workflow.fail_register = True
        assert plugin_env._register_workflow() == []
        assert any("could not register workflow" in text for level, text, _ in bn.LOG)

    def test_api_unavailable(self, plugin_env, monkeypatch):
        def broken(*args, **kwargs):
            raise TypeError("old API")

        monkeypatch.setattr(plugin_env, "Activity", broken)
        assert plugin_env._register_workflow() == []
        monkeypatch.undo()
        monkeypatch.setattr(bn.Workflow, "clone", lambda self, name=None, activity="": (_ for _ in ()).throw(RuntimeError("x")))
        assert plugin_env._register_workflow() == []
        assert any("could not extend workflow" in text for level, text, _ in bn.LOG)

    def test_activity_rewrites_mlil(self, plugin_env):
        bv = make_view()
        func = bv.functions[0]
        context = bn.AnalysisContext(func, func.mlil)
        plugin_env.activity_action(context)
        assert context.mlil.text() == ["r = a + b", "s = 0", "return r + s"]
        assert any("2 rewrite(s) in sub_1000" in text for level, text, _ in bn.LOG if level == "info")

    def test_activity_uses_view_settings(self, plugin_env):
        bv = make_view()
        bn.Settings().set_string_list("ilRewrite.packs", [], bv)
        bn.Settings().set_bool("ilRewrite.foldConstants", False, bv)
        func = bv.functions[0]
        context = bn.AnalysisContext(func, func.mlil)
        plugin_env.activity_action(context)
        assert context.mlil_assignments == []

    def test_activity_failure_leaves_mlil(self, plugin_env, monkeypatch):
        monkeypatch.setattr(adapter, "rewrite_mlil", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rewrite failed")))
        bv = make_view()
        context = bn.AnalysisContext(bv.functions[0], bv.functions[0].mlil)
        plugin_env.activity_action(context)
        assert context.mlil_assignments == []
        assert any("workflow activity failed" in text for level, text, _ in bn.LOG if level == "error")


class TestCommandTable:
    def test_commands_are_guarded(self, plugin_env):
        plugin_env.register()
        command = bn.PluginCommand.find(MENU + "Remove IL Rewrite Comments")
        assert command.action(None) is None
        assert any("Remove IL Rewrite Comments failed" in text for level, text, _ in bn.LOG if level == "error")
        assert command.action.__name__ == "cmd_clear_annotations"

    def test_validity(self, plugin_env):
        plugin_env.register()
        for command in bn.PluginCommand.registered:
            args = (object(), object()) if command.kind == "function" else (object(),)
            assert command.is_valid(*args) is True
            assert command.is_valid(*([None] * len(args))) is False
            assert command.description and command.name.startswith(MENU)
