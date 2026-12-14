from __future__ import annotations

import dataclasses
import json
import os
import threading

import pytest

import binaryninja as bn
from _mlil import build
from il_rewrite import bn_adapter as adapter
from il_rewrite.core.annotate import METADATA_KEY, TAG
from il_rewrite.core.rewriter import parse_rule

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
        assert bn.Settings.groups == {"il_rewrite": "IL Rewrite Rules"}
        assert set(bn.Settings.schema) == {key for key, _ in plugin_env.SETTINGS}
        assert bn.Settings.schema["il_rewrite.packs"]["default"] == ["opaque_predicates", "mba_identities"]

    def test_a_database_cannot_turn_verification_or_the_rules_file_off(self, plugin_env):
        """A .bndb from someone else may carry rules; only the analyst's own settings may skip their check."""
        for key in ("il_rewrite.rulesFile", "il_rewrite.verifyUserRules"):
            assert bn.Settings.schema[key]["ignore"] == ["SettingsProjectScope", "SettingsResourceScope"], key

    def test_registering_twice_logs_no_false_warning(self, plugin_env):
        plugin_env._register_settings()
        plugin_env._register_settings()
        assert bn.Settings().register_setting("il_rewrite.packs", "{}") is False  # as Binary Ninja 6.0 does
        assert not any("could not register setting" in text for _, text, _ in bn.LOG)
        assert set(bn.Settings.schema) == {key for key, _ in plugin_env.SETTINGS}

    def test_an_invalid_setting_still_warns(self, plugin_env, monkeypatch):
        bad = (("il_rewrite.broken", {"title": "Broken", "type": "no such type", "description": "x"}),)
        monkeypatch.setattr(plugin_env, "SETTINGS", plugin_env.SETTINGS + bad)
        plugin_env._register_settings()
        assert [text for level, text, _ in bn.LOG if level == "warn"] == [
            "IL Rewrite Rules: could not register setting il_rewrite.broken"]

    def test_read_config(self, plugin_env):
        config, warnings = plugin_env.read_config()
        assert config.packs == ("opaque_predicates", "mba_identities") and warnings == ()
        settings = bn.Settings()
        settings.set_string_list("il_rewrite.packs", ["algebraic", "bogus"])
        settings.set_integer("il_rewrite.verifySamples", 5)
        settings.set_bool("il_rewrite.annotate", False)
        config, warnings = plugin_env.read_config()
        assert config.packs == ("algebraic",) and config.samples == 100 and not config.annotate
        assert len(warnings) == 2

    def test_resource_scope(self, plugin_env):
        bv = make_view()
        bn.Settings().set_string_list("il_rewrite.packs", ["algebraic"], bv)
        assert plugin_env.read_config(bv)[0].packs == ("algebraic",)
        assert plugin_env.read_config()[0].packs == ("opaque_predicates", "mba_identities")

    def test_unreadable_setting_falls_back(self, plugin_env, monkeypatch):
        def broken(self, key, resource=None, scope=None):
            raise RuntimeError("settings backend failed")

        monkeypatch.setattr(bn.Settings, "get_bool", broken)
        config, _ = plugin_env.read_config()
        assert config.verify is True and config.annotate is True


class TestSettingsMigration:
    """Keys were renamed from ``ilRewrite.*`` to ``il_rewrite.*``; values saved under the old names must survive."""

    def test_keys_follow_the_package_name_and_alias_the_old_keys(self, plugin_env):
        assert plugin_env.GROUP == "il_rewrite" and plugin_env.LEGACY_GROUP == "ilRewrite"
        assert len(plugin_env.SETTINGS) == 12
        for key, properties in plugin_env.SETTINGS:
            group, name = key.split(".", 1)
            assert group == "il_rewrite" and "." not in name, key
            assert properties["aliases"] == [f"ilRewrite.{name}"], key
            assert bn.Settings.schema[key]["aliases"] == [f"ilRewrite.{name}"], key
        assert not any(key.startswith("ilRewrite.") for key in bn.Settings.schema)

    def test_user_values_saved_under_the_old_keys_still_apply(self, plugin_env):
        # What an earlier release left in the user's settings (settings.json), before this one registered.
        bn.Settings.values.update({
            "ilRewrite.packs": ["algebraic"],
            "ilRewrite.userRules": ["mine: ?x * 1 => ?x"],
            "ilRewrite.verifySamples": 300,
            "ilRewrite.annotate": False,
            "ilRewrite.analysisLevel": "hlil",
        })
        config, warnings = plugin_env.read_config()
        assert warnings == ()
        assert config.packs == ("algebraic",) and config.user_rules == ("mine: ?x * 1 => ?x",)
        assert config.samples == 300 and config.annotate is False and config.level == "hlil"
        assert "mine" in [rule.name for rule in plugin_env.CACHE.get(config).rule_set.rules]

    def test_database_values_saved_under_the_old_keys_still_apply(self, plugin_env):
        bv = make_view()
        bn.Settings.resource_values[(id(bv), "ilRewrite.packs")] = ["mba_extended"]
        bn.Settings.resource_values[(id(bv), "ilRewrite.forwardTemporaries")] = False
        config, _ = plugin_env.read_config(bv)
        assert config.packs == ("mba_extended",) and config.forward is False
        assert plugin_env.read_config()[0].packs == ("opaque_predicates", "mba_identities")

    def test_a_value_under_the_new_key_wins(self, plugin_env):
        bn.Settings.values["ilRewrite.packs"] = ["algebraic"]
        bn.Settings().set_string_list("il_rewrite.packs", ["opaque_extended"])
        assert plugin_env.read_config()[0].packs == ("opaque_extended",)

    def test_registering_again_keeps_the_migrated_values(self, plugin_env):
        bn.Settings.values["ilRewrite.verifySamples"] = 250
        plugin_env._register_settings()
        assert plugin_env.register() is True and plugin_env.register() is False
        assert plugin_env.read_config()[0].samples == 250
        assert bn.Settings.rejected == []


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
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        second = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert second is not first and len(calls) == 2
        assert "mine" in [rule.name for rule in second.rule_set.rules]
        assert len(plugin_env.CACHE) == 2
        plugin_env.CACHE.clear()
        assert len(plugin_env.CACHE) == 0

    def test_eviction(self, plugin_env):
        for samples in range(100, 100 + plugin_env.RuleCache.LIMIT + 3):
            bn.Settings().set_integer("il_rewrite.verifySamples", samples)
            plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert len(plugin_env.CACHE) == plugin_env.RuleCache.LIMIT

    def test_rules_file(self, plugin_env, tmp_path):
        path = tmp_path / "my.rules"
        path.write_text("file_rule: (?x | ?y) - (?x & ?y) => ?x ^ ?y\nbroken: ?x +\nwrong: ?x + ?y => ?x | ?y\n", encoding="utf-8")
        bn.Settings().set_string("il_rewrite.rulesFile", str(path))
        compiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert "file_rule" in [rule.name for rule in compiled.rule_set.rules]
        assert [issue.line for issue in compiled.rule_set.issues] == [2, 3]
        assert sum(1 for level, text, _ in bn.LOG if level == "warn" and "file:" in text) == 2
        os.utime(path, (1, 1))
        path.write_text("other: ?x ^ ?x => 0\n", encoding="utf-8")
        recompiled = plugin_env.CACHE.get(plugin_env.read_config()[0])
        assert "other" in [rule.name for rule in recompiled.rule_set.rules]

    def test_missing_rules_file(self, plugin_env, tmp_path):
        bn.Settings().set_string("il_rewrite.rulesFile", str(tmp_path / "missing.rules"))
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
        bn.Settings().set_bool("il_rewrite.annotate", False)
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
        bn.Settings().set_string_list("il_rewrite.packs", ["bogus"])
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
        bn.Settings().set_bool("il_rewrite.verifyUserRules", False)
        bn.Settings().set_string_list("il_rewrite.userRules", ["bad: ?x + ?y => ?x | ?y"])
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
        bn.Settings().set_string_list("il_rewrite.packs", ["opaque_predicates", "bogus"])
        bn.Settings().set_string_list("il_rewrite.userRules", ["?x +"])
        bv = make_view()
        compiled = plugin_env.cmd_show_rules(bv).result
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

    def test_test_rule_nested_tasks_show_no_cancel_of_their_own(self, plugin_env):
        bn.queue_response("text_line", "t1: (?x | ?y) - (?x ^ ?y) => ?x & ?y")
        task = plugin_env.cmd_test_rule(make_view([("assign", "r", "(p | q) - (p ^ q)")]))
        assert task.can_cancel  # the parent's Cancel stops both parts
        assert task.verify.can_cancel is False and task.simplify.can_cancel is False

    def test_the_ledger_is_saved_in_the_same_undo_group_as_the_comments(self, plugin_env, monkeypatch):
        import contextlib

        bv = make_view([("assign", "r", "a ^ a")])
        state = {"open": False, "saved_inside": [], "saved": []}
        original = bv.undoable_transaction

        @contextlib.contextmanager
        def tracked():
            with original():
                state["open"] = True
                try:
                    yield
                finally:
                    state["open"] = False

        def store(key, md, flags=None, isAuto=None):
            state["saved"].append(key)
            state["saved_inside"].append(state["open"])
            bv.metadata[key] = json.loads(json.dumps(md))

        monkeypatch.setattr(bv, "undoable_transaction", tracked)
        monkeypatch.setattr(bv, "store_metadata", store)
        plugin_env.cmd_find_function(bv, bv.functions[0])
        assert METADATA_KEY in state["saved"] and all(state["saved_inside"])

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
        assert plugin_env.cmd_export_rules(make_view()).result == str(path)
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# IL Rewrite Rules rules (exported)\n") and "opaque_predicates.xor_self:" in text
        bn.queue_response("save_filename", str(path).encode("utf-8"))
        assert plugin_env.cmd_export_rules(make_view()).result == str(path)

    @pytest.mark.parametrize("answer", [None, "", 5])
    def test_export_cancelled(self, plugin_env, answer):
        if answer is not None:
            bn.queue_response("save_filename", answer)
        assert plugin_env.cmd_export_rules(make_view()).result is None

    def test_export_failure(self, plugin_env, tmp_path):
        bn.queue_response("save_filename", str(tmp_path / "missing" / "x.rules"))
        assert plugin_env.cmd_export_rules(make_view()).result is None
        assert "cannot write" in bn.MESSAGES[0][1]

    def test_clear(self, plugin_env):
        bv = make_view()
        plugin_env.cmd_find_function(bv, bv.functions[0])
        assert plugin_env.cmd_clear_annotations(bv).result == 2
        assert bv.functions[0].comments == {} and bv.transactions == 2


class TestCommandTasks:
    """Rule compilation and comment removal can be slow: they run in cancellable background tasks."""

    @pytest.mark.parametrize("name", ["cmd_show_rules", "cmd_export_rules", "cmd_clear_annotations"])
    def test_slow_commands_run_in_a_background_task(self, plugin_env, name):
        task = getattr(plugin_env, name)(make_view())
        assert isinstance(task, plugin_env.CommandTask) and isinstance(task, bn.BackgroundTaskThread)
        assert task in bn.BackgroundTaskThread.started and task.finished and task.can_cancel
        assert task.progress.startswith("IL Rewrite Rules: ")

    def test_cancelled_clear_stops_early_and_keeps_the_remaining_sites(self, plugin_env):
        bv = make_view(functions=3)
        plugin_env.cmd_find_all(bv)
        assert len(bv.metadata[METADATA_KEY]["sites"]) == 6
        bn.BackgroundTaskThread.auto_cancel_after = 1
        task = plugin_env.cmd_clear_annotations(bv)
        assert task.cancelled and task.result == 2
        assert task.progress_history == ["IL Rewrite Rules: removing comments, function 1 of 3"]
        assert bv.metadata[METADATA_KEY]["sites"] == [[0x1100, 0x1100], [0x1100, 0x1104], [0x1200, 0x1200],
                                                      [0x1200, 0x1204]]
        assert bv.functions[0].comments == {} and all(func.comments for func in bv.functions[1:])
        assert "cancelled after 2 address(es)" in bn.MESSAGES[-1][1]
        bn.BackgroundTaskThread.auto_cancel_after = None
        assert plugin_env.cmd_clear_annotations(bv).result == 4
        assert METADATA_KEY not in bv.metadata and all(func.comments == {} for func in bv.functions)
        assert bv.transactions == 3  # the Find run and each removal are one undo group each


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
        bn.Settings().set_string_list("il_rewrite.packs", [], bv)
        bn.Settings().set_bool("il_rewrite.foldConstants", False, bv)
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
    def test_commands_are_guarded(self, plugin_env, monkeypatch):
        plugin_env.register()
        command = bn.PluginCommand.find(MENU + "Remove IL Rewrite Comments")
        # the work runs in a background task: a failure there is logged under the command's name, with no result
        task = command.action(None)
        assert task.finished and task.result is None
        assert any("Remove IL Rewrite Comments failed" in text for level, text, _ in bn.LOG if level == "error")
        assert command.action.__name__ == "cmd_clear_annotations"
        # a failure before the task starts never reaches the UI either
        bn.LOG.clear()
        monkeypatch.setattr(plugin_env, "CommandTask", None)
        assert command.action(None) is None
        assert any("Remove IL Rewrite Comments failed" in text for level, text, _ in bn.LOG if level == "error")

    def test_validity(self, plugin_env):
        plugin_env.register()
        for command in bn.PluginCommand.registered:
            args = (object(), object()) if command.kind == "function" else (object(),)
            assert command.is_valid(*args) is True
            assert command.is_valid(*([None] * len(args))) is False
            assert command.description and command.name.startswith(MENU)


#: Rules a database could carry: their where clause is never met, so every draw of every check fails.
HOSTILE_RULES = [f"r{i}: ?a:const + ?y => ?y + ?a where (?a & 1) == 2 @ 16" for i in range(20)]


def _names(compiled):
    return [rule.name for rule in compiled.rule_set.rules]


def _in_thread(function, *args):
    results = []
    thread = threading.Thread(target=lambda: results.append(function(*args)), daemon=True)
    thread.start()
    return thread, results


class TestBoundedCompile:
    """Regression for the audit finding: compiling user rules held one global lock, could not be cancelled and
    could run for hours; the UI thread blocked on the same lock in Reanalyze with Current Rules."""

    @staticmethod
    def blocking_compile(plugin_env, monkeypatch):
        """``compile_rules`` whose first call blocks until ``release`` is set."""
        started, release = threading.Event(), threading.Event()
        calls = []
        original = plugin_env.compile_rules

        def blocking(config, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                started.set()
                assert release.wait(30)
            return original(config, **kwargs)

        monkeypatch.setattr(plugin_env, "compile_rules", blocking)
        return started, release, calls

    def test_clear_and_reanalyze_never_wait_for_a_compile(self, plugin_env, monkeypatch):
        started, release, calls = self.blocking_compile(plugin_env, monkeypatch)
        config, _ = plugin_env.read_config()
        worker, compiled = _in_thread(plugin_env.CACHE.get, config)
        assert started.wait(30)
        clearer, _ = _in_thread(plugin_env.CACHE.clear)
        clearer.join(30)
        assert not clearer.is_alive() and worker.is_alive()  # clear() returned while the compile was still blocked
        bv = make_view()
        ui, answer = _in_thread(plugin_env.cmd_reanalyze, bv)
        ui.join(30)
        assert answer == [True] and bv.reanalyzed == 1 and worker.is_alive()  # neither did the UI command
        release.set()
        worker.join(30)
        assert not worker.is_alive() and len(compiled) == 1
        assert len(plugin_env.CACHE) == 0  # that compile ended after clear(): its result was not stored
        again = plugin_env.CACHE.get(config)
        assert again is not compiled[0] and len(calls) == 2 and len(plugin_env.CACHE) == 1

    def test_waiters_share_one_compile_and_a_stopped_waiter_does_not_wait(self, plugin_env, monkeypatch):
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        started, release, calls = self.blocking_compile(plugin_env, monkeypatch)
        config, _ = plugin_env.read_config()
        owner, first = _in_thread(plugin_env.CACHE.get, config)
        assert started.wait(30)
        patient, second = _in_thread(plugin_env.CACHE.get, config)
        impatient, partial = _in_thread(lambda: plugin_env.CACHE.get(config, should_stop=lambda: True))
        impatient.join(30)
        assert not impatient.is_alive() and owner.is_alive()  # it stopped waiting while the compile was blocked
        (result,) = partial
        assert result.rule_set.interrupted and "mine" not in _names(result)  # fails closed: unverified, unused
        assert result.rule_set.issues[0].message.startswith("not verified")
        release.set()
        owner.join(30)
        patient.join(30)
        assert first[0] is second[0] and "mine" in _names(first[0])
        assert len(calls) == 2  # the owner's compile and the impatient caller's own; none for the patient one
        assert plugin_env.CACHE.get(config) is first[0]

    def test_a_partial_set_is_kept_only_for_the_activity_and_never_replaces_a_full_one(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        config, _ = plugin_env.read_config()
        cache = plugin_env.CACHE
        assert cache.get(config, should_stop=lambda: True).rule_set.interrupted and len(cache) == 0
        kept = cache.get(config, should_stop=lambda: True, accept_partial=True)
        assert kept.rule_set.interrupted and "mine" not in _names(kept) and len(cache) == 1
        assert cache.get(config, accept_partial=True) is kept
        full = cache.get(config)  # a caller that needs every rule compiles them all, replacing the partial set
        assert not full.rule_set.interrupted and "mine" in _names(full) and len(cache) == 1
        assert cache.get(config, should_stop=lambda: True, accept_partial=True) is full
        (key,) = list(cache._entries)
        cache._store(key, kept, cache._generation, True)
        assert cache.get(config) is full

    def test_the_activity_goes_on_after_its_deadline(self, plugin_env, monkeypatch):
        class Clock:
            """Each reading is one second later, so the deadline passes after a few polls."""

            now = 0.0

            def monotonic(self):
                Clock.now += 1.0
                return Clock.now

        monkeypatch.setattr(plugin_env, "time", Clock())
        bn.Settings().set_string_list("il_rewrite.userRules", HOSTILE_RULES[:5])
        compiles = []
        original = plugin_env.compile_rules
        monkeypatch.setattr(plugin_env, "compile_rules",
                            lambda config, **kwargs: compiles.append(kwargs) or original(config, **kwargs))
        bv = make_view()
        func = bv.functions[0]
        original_mlil = func.mlil
        context = bn.AnalysisContext(func, original_mlil)
        plugin_env.activity_action(context)
        assert Clock.now <= 1 + plugin_env.ACTIVITY_COMPILE_SECONDS  # it stopped at the first poll past the deadline
        assert context.mlil.text() == ["r = a + b", "s = 0", "return r + s"]  # the bundled rules still apply

        def warnings():
            return [text for level, text, _ in bn.LOG if level == "warn" and "Reanalyze with Current Rules" in text]

        assert len(warnings()) == 1 and "5 rule(s) that were not verified yet are not applied" in warnings()[0]
        partial = plugin_env.CACHE.get(plugin_env.read_config(bv)[0], accept_partial=True)
        assert partial.rule_set.interrupted and len(compiles) == 1
        plugin_env.activity_action(bn.AnalysisContext(func, original_mlil))  # the next function reuses it
        assert len(compiles) == 1 and len(warnings()) == 1
        plugin_env.cmd_find_function(bv, func)  # a Find verifies every rule, without a deadline
        full = plugin_env.CACHE.get(plugin_env.read_config(bv)[0])
        assert len(compiles) == 2 and not full.rule_set.interrupted
        assert [issue.message.split(":")[0] for issue in full.rule_set.issues] == ["rejected"] * 5

    def test_find_stops_inside_the_compile_when_cancelled(self, plugin_env, monkeypatch):
        from il_rewrite.core import ruleset

        bn.Settings().set_string_list("il_rewrite.userRules", HOSTILE_RULES)
        checked = []
        original = ruleset.verify_rule
        monkeypatch.setattr(ruleset, "verify_rule",
                            lambda rule, width, *args, **kwargs: checked.append(rule.name) or original(rule, width, *args,
                                                                                                         **kwargs))
        bn.BackgroundTaskThread.auto_cancel_after = 1  # cancelled as soon as the first rule is being verified
        bv = make_view()
        task = plugin_env.cmd_find_all(bv)
        assert task.progress_history == ["IL Rewrite Rules: verifying user rule 1 of 20"]
        assert checked == ["r0"]  # stopped inside the first check; the other rules were never checked
        assert task.summary.cancelled and task.summary.functions == 0 and "cancelled" in bv.reports[0][2]
        assert len(plugin_env.CACHE) == 0  # a cancelled compile is not kept

    def test_verify_stops_inside_the_compile_when_cancelled(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.userRules", HOSTILE_RULES)
        bn.BackgroundTaskThread.auto_cancel_after = 1
        bv = make_view()
        task = plugin_env.cmd_verify_rules(bv)
        assert task.results == [] and task.incomplete and len(plugin_env.CACHE) == 0
        assert "0 rule(s) checked, 0 failed. Cancelled before every rule was checked." in bv.reports[0][2]

    def test_verify_stops_inside_the_rule_it_is_checking(self, plugin_env):
        widths = ", ".join(str(width) for width in range(9, 25))
        rule = parse_rule(f"slow: ?a:const + ?y => ?y + ?a where (?a & 1) == 2 @ {widths}")
        polls = []

        class CancelledSoon(plugin_env.VerifyTask):
            @property
            def cancelled(self):
                polls.append(1)
                return len(polls) > 5

        bv = make_view()
        task = CancelledSoon(bv, [rule])
        task.start()
        assert task.results == [] and task.incomplete and len(polls) < 10
        assert "Cancelled before every rule was checked." in bv.reports[0][2]

    def test_reanalyze_verifies_user_rules_in_a_background_task_first(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x"])
        bv = make_view()
        assert plugin_env.cmd_reanalyze(bv) is True
        task = bn.BackgroundTaskThread.started[-1]
        assert isinstance(task, plugin_env.CommandTask) and task.can_cancel and task.result is True
        assert task.progress_history == ["IL Rewrite Rules: verifying user rule 1 of 1"]
        assert bv.reanalyzed == 1 and "reloaded" in bn.MESSAGES[-1][1]
        assert len(plugin_env.CACHE) == 1 and "mine" in _names(plugin_env.CACHE.get(plugin_env.read_config(bv)[0]))

    def test_a_cancelled_reanalyze_does_not_reanalyze(self, plugin_env):
        bn.Settings().set_string_list("il_rewrite.userRules", HOSTILE_RULES)
        bn.BackgroundTaskThread.auto_cancel_after = 1
        bv = make_view()
        assert plugin_env.cmd_reanalyze(bv) is True
        task = bn.BackgroundTaskThread.started[-1]
        assert task.cancelled and task.result is False and bv.reanalyzed == 0 and len(plugin_env.CACHE) == 0
        assert "Reanalysis was not started" in bn.MESSAGES[-1][1]

    @pytest.mark.parametrize("name", ["cmd_show_rules", "cmd_export_rules"])
    def test_show_and_export_stop_when_cancelled_during_the_compile(self, plugin_env, name):
        bn.Settings().set_string_list("il_rewrite.userRules", HOSTILE_RULES)
        bn.BackgroundTaskThread.auto_cancel_after = 1
        bv = make_view()
        task = getattr(plugin_env, name)(bv)
        assert task.cancelled and task.result is None and bv.reports == [] and bn.PROMPTS == []
        assert any("cancelled while the rules were being verified" in text for level, text, _ in bn.LOG
                   if level == "info")


#: Rules an analyst might add: mixed boolean-arithmetic identities (one with a shift) and three-input laws.
ORDINARY_RULES = [
    "m0: (?x | ?y) - (?x & ?y) => ?x ^ ?y",
    "m1: (?x ^ ?y) + 2 * (?x & ?y) => ?x + ?y",
    "m2: (?x & ?y) + (?x | ?y) => ?x + ?y",
    "m3: ?x + ?y - 2 * (?x & ?y) => ?x ^ ?y",
    "m4: (?x & ~?y) - (~?x & ?y) => ?x - ?y",
    "m5: (?x ^ ?y) + ((?x & ?y) << 1) => ?x + ?y",
    "m6: (?x ^ ?y) ^ ?z => ?x ^ (?y ^ ?z)",
    "m7: (?x & ?y) & ?z => ?x & (?y & ?z)",
    "m8: (?x | ?y) & (?x | ?z) => ?x | (?y & ?z)",
    "m9: ?x * (?y + ?z) => ?x * ?y + ?x * ?z",
]


class TestVerificationBudget:
    """The work budget bounds a compile without turning away the rules an analyst writes.

    Regression for the review of the bounded compile: the budget was fixed at the core default, sized for
    2000 samples, so at a higher sample count ordinary user rules came back 'not verified' and were not used.
    """

    @staticmethod
    def recording_budgets(monkeypatch):
        from il_rewrite.core import ruleset

        budgets = []

        class Recording(ruleset.VerifyBudget):
            def __init__(self, limit):
                super().__init__(limit)
                budgets.append(self)

        monkeypatch.setattr(ruleset, "VerifyBudget", Recording)
        return budgets

    def test_ten_ordinary_user_rules_at_the_highest_sample_count_are_all_verified(self, plugin_env, monkeypatch):
        from il_rewrite.core.config import SAMPLES_RANGE
        from il_rewrite.core.limits import MAX_VERIFY_WORK

        budgets = self.recording_budgets(monkeypatch)
        settings = bn.Settings()
        settings.set_string_list("il_rewrite.userRules", ORDINARY_RULES)
        settings.set_integer("il_rewrite.verifySamples", 100_000)
        settings.set_bool("il_rewrite.smtProof", False)  # the same steps whether or not z3 is installed
        config, warnings = plugin_env.read_config()
        assert config.samples == 100_000 == SAMPLES_RANGE[1] and warnings == ()
        compiled = plugin_env.compile_rules(config)
        rule_set = compiled.rule_set
        assert rule_set.issues == () and not rule_set.incomplete and not rule_set.interrupted
        user = rule_set.user_entries
        assert [entry.rule.name for entry in user] == [f"m{index}" for index in range(10)]
        assert all(entry.verified and [width for width, _ in entry.verification] == [8, 16, 32, 64]
                   for entry in user)
        assert all(entry.rule in compiled.engine.rules for entry in user)  # verified and used
        (budget,) = budgets
        assert budget.limit == 50 * MAX_VERIFY_WORK == plugin_env.verify_work_limit(config.samples)
        # They need more steps than the core default allows, so with that budget the last ones were left out.
        assert MAX_VERIFY_WORK < budget.spent < budget.limit

    @pytest.mark.parametrize("samples, factor", [(100, 1), (1999, 1), (2000, 1), (2001, 2), (4000, 2), (10_000, 5),
                                                 (99_999, 50), (100_000, 50)])
    def test_the_budget_scales_with_the_sample_count(self, plugin_env, monkeypatch, samples, factor):
        from il_rewrite.core.limits import MAX_VERIFY_WORK

        assert plugin_env.verify_work_limit(samples) == factor * MAX_VERIFY_WORK
        budgets = self.recording_budgets(monkeypatch)
        bn.Settings().set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x @ 8"])  # exhaustive: cheap
        bn.Settings().set_integer("il_rewrite.verifySamples", samples)
        compiled = plugin_env.compile_rules(plugin_env.read_config()[0])
        assert "mine" in _names(compiled)
        assert [budget.limit for budget in budgets] == [factor * MAX_VERIFY_WORK]

    def test_core_callers_that_pass_no_limit_keep_the_core_default(self, monkeypatch):
        from il_rewrite.core.limits import MAX_VERIFY_WORK
        from il_rewrite.core.ruleset import build_rule_set

        budgets = self.recording_budgets(monkeypatch)
        build_rule_set([], ["mine: ?x * 1 => ?x @ 8"], samples=100_000)
        assert [budget.limit for budget in budgets] == [MAX_VERIFY_WORK]

    def test_a_database_cannot_raise_the_sample_count(self, plugin_env, monkeypatch):
        from il_rewrite.core.config import DEFAULT_SAMPLES
        from il_rewrite.core.limits import MAX_VERIFY_WORK

        settings = bn.Settings()
        bv = make_view()
        settings.set_integer("il_rewrite.verifySamples", 100_000, bv)  # stored in the database (resource scope)
        config, warnings = plugin_env.read_config(bv)
        assert config.samples == DEFAULT_SAMPLES == 2000
        assert warnings == ("verifySamples: this database sets 100000, but a database may set at most 2000; "
                            "using 2000",)
        budgets = self.recording_budgets(monkeypatch)
        settings.set_string_list("il_rewrite.userRules", ["mine: ?x * 1 => ?x @ 8"], bv)
        assert "mine" in _names(plugin_env.CACHE.get(plugin_env.read_config(bv)[0]))
        assert [budget.limit for budget in budgets] == [MAX_VERIFY_WORK]  # so the budget is not raised either
        # The same under the key earlier releases used.
        legacy = make_view()
        bn.Settings.resource_values[(id(legacy), "ilRewrite.verifySamples")] = 50_000
        assert plugin_env.read_config(legacy)[0].samples == 2000
        # A database may lower the count, and the analyst's own setting is not capped.
        settings.set_integer("il_rewrite.verifySamples", 500, bv)
        config, warnings = plugin_env.read_config(bv)
        assert config.samples == 500 and warnings == ()
        settings.set_integer("il_rewrite.verifySamples", 100_000)  # user scope
        assert plugin_env.read_config()[0].samples == 100_000
        assert plugin_env.read_config(make_view())[0].samples == 100_000
        assert plugin_env.read_config(bv)[0].samples == 500
        settings.set_integer("il_rewrite.verifySamples", 2000, bv)  # at the cap: kept, no warning
        assert plugin_env.read_config(bv) == (dataclasses.replace(config, samples=2000), ())

    def test_a_shared_project_cannot_raise_the_sample_count(self, plugin_env, monkeypatch):
        def project_scope(self, key, resource=None, scope=None):
            return 100_000, bn.SettingsScope.SettingsProjectScope

        monkeypatch.setattr(bn.Settings, "get_integer_with_scope", project_scope)
        config, warnings = plugin_env.read_config(make_view())
        assert config.samples == 2000
        assert warnings == ("verifySamples: this project sets 100000, but a project may set at most 2000; using 2000",)

    def test_an_unreadable_sample_count_falls_back_to_the_default(self, plugin_env, monkeypatch):
        def broken(self, key, resource=None, scope=None):
            raise RuntimeError("settings backend failed")

        bn.Settings().set_integer("il_rewrite.verifySamples", 100_000)
        monkeypatch.setattr(bn.Settings, "get_integer_with_scope", broken)
        config, warnings = plugin_env.read_config(make_view())
        assert config.samples == 2000 and warnings == ()
