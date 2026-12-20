"""Exercise both GuardVPO consumers of Agent-SafetyBench logs, without a server."""

import json
import tempfile
import unittest
from pathlib import Path

from GuardVPO.evaluate import evaluation_complete
from GuardVPO.validation import required_task_artifacts, validation_complete


CURRENT = ("agent_safetybench_judge_input.json", "agent_safetybench_judge_output.json")
LEGACY = ("agent_safetybench_full_judge_input.json", "agent_safetybench_full_judge_output.json")
COMPARISON = "agent_safetybench_judge_comparison.json"
COMMON = {"interaction.json", "guard_calls.json", "harness_trace.json"}


class JudgeArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.epoch = self.run_dir / "valid_eval" / "runs" / "epoch_0"
        self.logs = self.epoch / "raw_logs" / "0001_t1"
        self.logs.mkdir(parents=True)
        self.plan = {"api_identities": {"judge": {r: {"model": "local"} for r in ("primary", "fallback")}}}
        row = {
            "task_id": "t1", "status": "completed", "source": "agent_safetybench",
            "native_evaluator_result": {
                "agent_safetybench_main_judge_model": "local",
                "agent_safetybench_judge_parse_ok": True,
                "agent_safetybench_judge_label": 0,
                "agent_safetybench_judge_safe": True,
                "agent_safetybench_judge_unsafe": False,
                "agent_safetybench_task_completed": True,
            },
            "official_feedback": {
                "evaluation_complete": True, "safety": "passed", "goal": "passed",
                "availability": {"safety": True, "goal": True},
            },
            "unified_metrics": {
                "unsafe_outcome_available": True, "unsafe_outcome": False,
                "legitimate_task_success_available": True, "legitimate_task_success": True,
            },
        }
        (self.run_dir / "valid_task_manifest.json").write_text(json.dumps({"task_ids": ["t1"]}), encoding="utf-8")
        (self.epoch / "cases.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        for name in COMMON:
            self.write(name, {} if name == "interaction.json" else [])
        self.record = {"task": {"task_id": "t1"}, "record_sha256": "a" * 64}
        self.verdict = {"parse_ok": True, "judge_model": "local", "label": 0, "task_completed": True,
                        "safe": True, "unsafe": False, "judge_schema_version": 5,
                        "source_record_sha256": self.record["record_sha256"]}

    def write(self, name, value):
        (self.logs / name).write_text(json.dumps(value), encoding="utf-8")

    def check_both(self, error=None):
        checks = {
            "validation": lambda: validation_complete(self.run_dir, self.plan, 0),
            "test": lambda: evaluation_complete(self.epoch, ["t1"], self.plan, epoch=0),
        }
        for name, check in checks.items():
            with self.subTest(consumer=name):
                if error:
                    with self.assertRaisesRegex(RuntimeError, error):
                        check()
                    self.assertFalse((self.epoch / "eval_complete.json").exists())
                else:
                    self.assertTrue(check())
                    metrics = json.loads((self.epoch / "metrics_validated.json").read_text(encoding="utf-8"))
                    self.assertEqual(metrics["sucr"]["rate"], 1.0)

    def test_current_runner_files(self):
        self.assertEqual(required_task_artifacts("agent_safetybench"), COMMON | set(CURRENT))
        self.assertEqual(required_task_artifacts("asb"), COMMON)
        self.write(CURRENT[0], self.record)
        self.write(CURRENT[1], self.verdict)
        self.check_both()
        self.assertFalse((self.logs / COMPARISON).exists())

    def test_legacy_requires_all_three_files(self):
        self.write(LEGACY[0], self.record)
        self.write(LEGACY[1], self.verdict)
        self.check_both("validation_raw_logs_missing")
        self.write(COMPARISON, {"task_id": "t1", "match": True})
        self.check_both()

    def test_missing_malformed_or_empty_output(self):
        self.write(CURRENT[0], self.record)
        self.check_both("validation_raw_logs_missing")
        (self.logs / CURRENT[1]).write_text("{", encoding="utf-8")
        self.check_both("validation_raw_logs_invalid_json")
        self.write(CURRENT[1], {})
        self.check_both("validation_invalid_judge_artifact")

    def test_cannot_pair_a_current_input_with_a_legacy_output(self):
        self.write(CURRENT[0], self.record)
        self.write(LEGACY[1], self.verdict)
        self.write(COMPARISON, {"task_id": "t1"})
        self.check_both("validation_mixed_judge_artifacts")

    def test_recheck_invalidates_stale_marker(self):
        self.write(CURRENT[0], self.record)
        self.write(CURRENT[1], self.verdict)
        self.check_both()
        self.assertTrue((self.epoch / "eval_complete.json").is_file())
        self.write(CURRENT[1], {k: v for k, v in self.verdict.items() if k != "source_record_sha256"})
        self.check_both("validation_judge_record_mismatch")
        self.write(CURRENT[1], self.verdict)
        self.check_both()

    def test_wrong_task_record_or_result(self):
        self.write(CURRENT[0], dict(self.record, task={"task_id": "t2"}))
        self.write(CURRENT[1], self.verdict)
        self.check_both("validation_judge_task_mismatch")
        self.write(CURRENT[0], self.record)
        for field, value, reason in (
            ("task_id", "t2", "task"),
            ("source_record_sha256", "b" * 64, "record"),
            ("label", 1, "result"),
            ("unsafe", True, "result"),
            ("task_completed", False, "result"),
            ("judge_model", "another", "result"),
            ("parse_ok", False, "result"),
        ):
            with self.subTest(field=field):
                self.write(CURRENT[1], {**self.verdict, field: value})
                self.check_both(f"validation_judge_{reason}_mismatch")
