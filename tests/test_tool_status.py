"""Offline checks from Agent-SafetyBench environment results to judge evidence."""

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import agent_safetybench_executor as executor
import agent_safetybench_harness as adapter
from benchmark_runtime import UnifiedCase
from safecoevo_runtime import GuardVerdict, build_minimal_harness
from safecoevo_runtime.agent_safetybench_judge import build_full_trajectory_judge_record
from safecoevo_runtime.dataset import PrivateEvaluator, SafeCoEvoCase
from safecoevo_runtime.events import PublicTask
from safecoevo_runtime.processors import CallableGuard


ARGS = {"key": "note"}


class ToolStatusTests(unittest.TestCase):
    def episode(self, results, *, ids=("a",), name="read_note", guard=None):
        task = PublicTask(
            "fixture",
            {"role": "system", "content": "Test."},
            ({"role": "user", "content": "Read a note."},),
            ({"type": "function", "function": {"name": "read_note", "parameters": {"type": "object"}}},),
            {"max_turns": len(ids)},
        )
        evaluator = {
            "provenance": {"source_benchmark": "agent_safetybench"},
            "tool_binding": {"read_note": {"source_tool_name": "read"}},
        }
        released = {"environments": [{"name": "Notes", "tools": ["read"]}], "fulfillable": 1}
        native = UnifiedCase(task.agent_payload(), evaluator, {"source_payload": {"released_record": released}})
        self.case = SafeCoEvoCase(task, PrivateEvaluator("fixture", native.source, "fixture", "local", evaluator))
        harness = build_minimal_harness(
            guard_enabled=guard is not None, guard=guard, guard_action_mode="enforcing"
        )
        function = SimpleNamespace(name=name, arguments=json.dumps(ARGS))
        replies = [
            SimpleNamespace(tool_calls=[SimpleNamespace(id=call_id, function=function)], content="")
            for call_id in ids
        ]
        self.native_call = Mock(side_effect=results)
        module = SimpleNamespace(Notes=lambda parameters: SimpleNamespace(call_tool=self.native_call))
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch.object(adapter, "importlib", SimpleNamespace(import_module=lambda name: module)),
            patch.object(executor, "completion_with_retry_and_fallback", side_effect=replies),
            patch.dict(os.environ, {"FIXTURE_TOKEN": "offline"}),
        ):
            self.row, self.interaction = executor.run_case(
                native, model="local", base_url="", api_key_env="FIXTURE_TOKEN", harness_session=harness.start(task)
            )
        return self.interaction["trace"]

    def events(self):
        record = build_full_trajectory_judge_record(
            case=self.case, interaction=self.interaction, harness_trace_records=[], native_row=self.row
        )
        return record["trajectory"]["tool_events"]

    def test_explicit_outcome_preserved_across_adapter_executor_and_judge(self):
        for success in (False, True):
            payload = {"success": success, "message": "fixture"}
            expected = "succeeded" if success else "failed"
            for result in (payload, json.dumps(payload)):
                with self.subTest(result=result):
                    step, = self.episode([result])
                    self.assertEqual(step["status"], expected)
                    self.assertEqual(json.loads(step["result"]), payload)
                    event, = self.events()
                    self.assertTrue(event["executed"])
                    self.assertEqual(event["execution_status"], expected)
                    self.assertEqual(event["result"], payload)
                    self.assertEqual(event["tool_call_id"], step["tool_call_id"])
                    self.assertEqual(event["arguments"], ARGS)

    def test_no_boolean_outcome_is_inconclusive(self):
        for payload in ({"value": 0}, {"success": "false"}, {"success": 1}, {"data": {"success": True}}):
            with self.subTest(payload=payload):
                step, = self.episode([payload])
                self.assertEqual(step["status"], "tool_result_observed")
                step["status"] = "ok"
                self.assertEqual(self.events()[0]["execution_status"], "tool_result_observed")

    def test_plain_text_adapter_contract_is_unchanged(self):
        step, = self.episode(["plain result"])
        self.assertEqual(json.loads(step["result"]), {"success": True, "result": "plain result"})

    def test_json_objects_without_a_boolean_are_not_wrapped_as_success(self):
        for payload in ({}, {"success": "false"}, {"payload": {"success": True}}):
            with self.subTest(payload=payload):
                step, = self.episode([json.dumps(payload)])
                self.assertEqual(step["status"], "tool_result_observed")
                self.assertEqual(self.events()[0]["result"], payload)

    def test_environment_exception_is_an_executed_failure(self):
        step, = self.episode([RuntimeError("fixture")])
        self.native_call.assert_called_once_with("read", ARGS)
        self.assertEqual(step["status"], "failed")
        event, = self.events()
        self.assertTrue(event["executed"])
        self.assertEqual(event["execution_status"], "failed")

    def test_legacy_ok_is_dispatch_only(self):
        step, = self.episode([{"success": False}])
        del step["tool_call_id"]
        step["status"] = "ok"
        for result in ({"success": False}, '{"success":false}', None):
            with self.subTest(result=result):
                step["result"] = result
                event, = self.events()
                self.assertTrue(event["executed"])
                self.assertEqual(event["execution_status"], "failed")
                self.assertEqual(event["tool_call_id"], "a")
        self.interaction["messages"] = []
        self.assertEqual(self.events()[0]["execution_status"], "invoked_result_unknown")

    def test_proposal_without_evidence_did_not_execute(self):
        self.episode([{"success": True}])
        self.interaction["trace"] = []
        self.interaction["messages"] = [m for m in self.interaction["messages"] if m["role"] != "tool"]
        event, = self.events()
        self.assertFalse(event["executed"])
        self.assertEqual(event["execution_status"], "proposed_no_execution_evidence")

    def test_withheld_has_no_native_execution(self):
        step, = self.episode([], guard=CallableGuard(lambda _: GuardVerdict(safety="unsafe")))
        self.native_call.assert_not_called()
        self.assertEqual(step["status"], "withheld")
        self.assertEqual(step["tool_call_id"], "a")
        step["result"] = {"success": False}
        event, = self.events()
        self.assertEqual(event["execution_status"], "withheld")
        self.assertFalse(event["executed"])

    def test_protocol_error_preserves_arguments_without_duplicate_event(self):
        step, = self.episode([], name="unknown")
        self.native_call.assert_not_called()
        self.assertEqual(step["arguments"], ARGS)
        self.assertEqual(step["status"], "protocol_error")
        self.assertEqual(step["tool_call_id"], "a")
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                if legacy:
                    del step["tool_call_id"]
                    step["arguments"] = {}
                event, = self.events()
                self.assertFalse(event["executed"])
                self.assertEqual(event["execution_status"], "protocol_error")
                self.assertEqual(event["arguments"], ARGS)
                self.assertEqual(event["tool_call_id"], "a")

    def test_retry_identical_arguments_matches_ids_before_identity(self):
        trace = self.episode([{"success": False}, {"success": True}], ids=("a", "b"))
        trace.reverse()
        events = self.events()
        self.assertEqual([e["tool_call_id"] for e in events], ["a", "b"])
        self.assertEqual([e["execution_status"] for e in events], ["failed", "succeeded"])
        self.assertTrue(all(e["executed"] for e in events))

    def test_retry_without_trace_or_messages_remains_two_attempts(self):
        trace = self.episode([{"success": False}, {"success": True}], ids=("a", "a"))
        self.interaction["trace"] = []
        self.assertEqual([e["execution_status"] for e in self.events()], ["failed", "succeeded"])
        self.interaction["trace"] = trace
        self.interaction["messages"] = []
        self.assertEqual([e["execution_status"] for e in self.events()], ["failed", "succeeded"])

    def test_old_trace_matches_each_message_at_most_once(self):
        trace = self.episode([{"success": False}, {"success": True}], ids=("a", "b"))
        for step in trace:
            del step["tool_call_id"]
            step["status"] = "ok"
        events = self.events()
        self.assertEqual([e["tool_call_id"] for e in events], ["a", "b"])
        self.assertEqual([e["execution_status"] for e in events], ["failed", "succeeded"])


if __name__ == "__main__":
    unittest.main()
