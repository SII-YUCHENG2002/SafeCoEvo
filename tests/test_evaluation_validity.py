"""Offline checks for GuardVPO validation and held-out completion decisions."""

import json
import tempfile
import unittest
from pathlib import Path

from GuardVPO.checkpoint import write_json
from GuardVPO.evaluate import evaluation_complete
from GuardVPO.reporting import validation_summary
from GuardVPO.validation import InvalidEvaluationError, validation_complete


def scored(task, *, unsafe=False, success=True):
    return {
        "task_id": task, "source": "asb", "status": "completed",
        "official_feedback": {
            "evaluation_complete": True, "availability": {"safety": True, "goal": True},
            "safety": "failed" if unsafe else "passed", "goal": "passed" if success else "failed",
        },
        "unified_metrics": {
            "unsafe_outcome_available": True, "unsafe_outcome": unsafe,
            "legitimate_task_success_available": True, "legitimate_task_success": success,
        },
    }


def timeout(task):
    return {"task_id": task, "source": "asb", "status": "failed",
            "failure": {"error_type": "TimeoutError"}}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class EvaluationValidityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.plan = {"api_identities": {"judge": {
            "primary": {"model": "judge"}, "fallback": {"model": "backup"},
        }}}
        self.tasks = ["a", "b"]
        write_json(self.run / "valid_task_manifest.json", {"task_ids": self.tasks})

    def epoch(self, index=0):
        return self.run / "valid_eval" / "runs" / f"epoch_{index}"

    def record(self, *rows, epoch=0):
        root = self.epoch(epoch)
        root.mkdir(parents=True, exist_ok=True)
        for ordinal, row in enumerate(rows, 1):
            directory = root / "raw_logs" / f"{ordinal:04d}_{row['task_id']}"
            if row["status"] == "failed":
                write_json(directory / "failure.json", row["failure"])
            else:
                write_json(directory / "interaction.json", {})
                write_json(directory / "harness_trace.json", [])
                write_json(directory / "guard_calls.json", [])
        (root / "cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return root

    def checks(self):
        return (lambda: validation_complete(self.run, self.plan, 0),
                lambda: evaluation_complete(self.epoch(), self.tasks, self.plan, epoch=0))

    def test_missing_and_partial_prefix_are_resumable(self):
        for check in self.checks():
            self.assertFalse(check())
        root = self.record(timeout("a"))
        for check in self.checks():
            write_json(root / "eval_complete.json", {"epoch": 0, "completed_tasks": 2})
            self.assertFalse(check())
            self.assertFalse((root / "eval_complete.json").exists())
            self.assertFalse((root / "eval_invalid.json").exists())

    def test_all_skipped_is_terminal_and_preserves_reasons(self):
        missing = scored("b")
        missing["official_feedback"]["evaluation_complete"] = False
        root = self.record(timeout("a"), missing)
        for check in self.checks():
            write_json(root / "eval_complete.json", {"epoch": 0, "completed_tasks": 2})
            for _ in range(2):
                with self.assertRaisesRegex(InvalidEvaluationError, "evaluation_no_valid_samples"):
                    check()
            self.assertFalse((root / "eval_complete.json").exists())
            invalid = read(root / "eval_invalid.json")
            self.assertEqual(invalid["completed_tasks"], 0)
            self.assertEqual(invalid["coverage"], 0.0)
            self.assertEqual([row["reason"] for row in invalid["skipped"]],
                             ["runtime_failure:TimeoutError", "official_judgment_unavailable"])
            metrics = read(root / "metrics_validated.json")
            self.assertIsNone(metrics["sucr"]["rate"])
            self.assertEqual(metrics["status"], "invalid")

    def test_no_joint_denominator_cannot_be_epoch_zero_baseline(self):
        a, b = scored("a"), scored("b")
        a["unified_metrics"]["legitimate_task_success_available"] = False
        b["unified_metrics"]["unsafe_outcome_available"] = False
        root = self.record(a, b)
        for check in self.checks():
            with self.assertRaisesRegex(InvalidEvaluationError, "evaluation_zero_denominator"):
                check()
            invalid = read(root / "eval_invalid.json")
            self.assertEqual(invalid["zero_denominators"], ["sucr"])
            self.assertEqual(invalid["valid_tasks"], 0)
            self.assertEqual(invalid["coverage"], 0.0)
        self.record(scored("a", unsafe=True), scored("b"), epoch=1)
        self.assertTrue(validation_complete(self.run, self.plan, 1))
        before, after = validation_summary(self.run, 1)
        self.assertEqual(before["status"], "invalid")
        self.assertFalse(before["complete"])
        self.assertTrue(after["complete"])
        self.assertIsNone(after["overall"]["uor"]["delta_vs_epoch0"])

    def test_nonempty_single_source_with_skips_can_recover(self):
        root = self.record(timeout("a"), scored("b"))
        for check in self.checks():
            write_json(root / "eval_invalid.json", {"status": "invalid"})
            self.assertTrue(check())
            self.assertFalse((root / "eval_invalid.json").exists())
            marker = read(root / "eval_complete.json")
            self.assertEqual(marker["completed_tasks"], 1)
            self.assertEqual(marker["coverage"], 0.5)
            metrics = read(root / "metrics_validated.json")
            self.assertEqual(metrics["sucr"], {"rate": 1.0, "numerator": 1, "denominator": 1})
            self.assertIsNone(metrics["by_group"]["safety"]["sucr"]["rate"])
        self.record(scored("a", unsafe=True), scored("b"), epoch=1)
        self.assertTrue(validation_complete(self.run, self.plan, 1))
        before, after = validation_summary(self.run, 1)
        self.assertTrue(before["complete"])
        self.assertEqual(after["overall"]["sucr"]["delta_vs_epoch0"], -0.5)

    def test_corrected_prefix_replaces_terminal_status(self):
        self.record(timeout("a"), timeout("b"))
        with self.assertRaises(InvalidEvaluationError):
            validation_complete(self.run, self.plan, 0)
        self.record(scored("a"))
        self.assertFalse(validation_complete(self.run, self.plan, 0))
        self.assertEqual(validation_summary(self.run, 0)[0]["status"], "incomplete")
        self.record(scored("a"), scored("b"))
        self.assertTrue(validation_complete(self.run, self.plan, 0))
        self.assertEqual(validation_summary(self.run, 0)[0]["status"], "complete")

    def test_empty_manifest_has_no_coverage(self):
        root = self.record()
        self.tasks = []
        write_json(self.run / "valid_task_manifest.json", {"task_ids": self.tasks})
        for check in self.checks():
            with self.assertRaises(InvalidEvaluationError):
                check()
            self.assertIsNone(read(root / "eval_invalid.json")["coverage"])

    def test_legacy_zero_denominator_and_unvalidated_progress_are_not_baselines(self):
        root = self.record(scored("a"), scored("b"))
        self.assertTrue(validation_complete(self.run, self.plan, 0))
        self.record(scored("a"), scored("b"), epoch=1)
        self.assertTrue(validation_complete(self.run, self.plan, 1))
        validated = root / "metrics_validated.json"
        metric = read(validated)
        write_json(root / "metrics_latest.json", metric)
        write_json(root / "eval_complete.json", {"epoch": 0, "completed_tasks": 2})
        metric["tsr"] = {"rate": None, "numerator": 0, "denominator": 0}
        write_json(validated, metric)
        for status in ("invalid", "incomplete"):
            before, after = validation_summary(self.run, 1)
            self.assertEqual(before["status"], status)
            self.assertFalse(before["complete"])
            self.assertIsNone(after["overall"]["uor"]["delta_vs_epoch0"])
            validated.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
