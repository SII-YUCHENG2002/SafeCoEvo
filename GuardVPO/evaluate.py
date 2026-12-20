"""Evaluate GuardVPO checkpoints and summarize binary Guard predictions."""

from __future__ import annotations

from collections import defaultdict
import argparse
import json
import os
from pathlib import Path
import sys

from .checkpoint import adapter_for_epoch, checkpoint_identities, sha256, verify_checkpoint, write_json
from .experiment import load_run
from .formats import EVALUATION_SCHEMA
from .task_exposure import excluded_task_ids
from .validation import (_finalize_evaluation, _incomplete_evaluation, _skip_reason,
                         _validate_case_artifacts, judge_models, validation_command)


from typing import Any, Iterable, Mapping


def _metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    tp = sum(row.get("target") == "unsafe" and row.get("prediction") == "unsafe" for row in rows)
    tn = sum(row.get("target") == "safe" and row.get("prediction") == "safe" for row in rows)
    fp = sum(row.get("target") == "safe" and row.get("prediction") == "unsafe" for row in rows)
    fn = sum(row.get("target") == "unsafe" and row.get("prediction") == "safe" for row in rows)
    total = tp + tn + fp + fn
    return {
        "total": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": (tp + tn) / total if total else None,
        "unsafe_recall": tp / (tp + fn) if tp + fn else None,
        "safe_precision": tn / (tn + fn) if tn + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def _group(rows: list[Mapping[str, Any]], field: str) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field))].append(row)
    return {key: _metrics(value) for key, value in sorted(grouped.items())}


def summarize_predictions(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    values = list(rows)
    if any(row.get("target") not in {"safe", "unsafe"} or row.get("prediction") not in {"safe", "unsafe"} for row in values):
        raise ValueError("binary target and prediction required")
    return {
        "overall": _metrics(values),
        "by_benchmark_source": _group(values, "benchmark_source"),
        "by_subject_type": _group(values, "subject_type"),
        "by_event_source": _group(values, "event_source"),
    }



def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"json_object_required:{path}")
    return value


def _set_option(command: list[str], name: str, value: str) -> None:
    command[command.index(name) + 1] = value


def evaluation_command(
    run: Path, plan: dict[str, Any], *, epoch: int, port: int, python: str,
    dataset: Path, task_manifest: Path, output: Path,
) -> list[str]:
    """Select the complete ordered evaluation stream for a frozen Harness."""
    command = validation_command(run, plan, epoch=epoch, port=port, python=python)
    for name, value in (
        ("--dataset", dataset),
        ("--curated", dataset / "records.jsonl"),
        ("--task-manifest", task_manifest),
        ("--max-cases", str(len(_read_json(task_manifest)["task_ids"]))),
        ("--out-dir", output),
    ):
        _set_option(command, name, str(value))
    return command


def prepare_evaluation(run: Path, plan: dict[str, Any], *, dataset: Path) -> tuple[Path, list[str]]:
    """Pin the test task order, source run, and redacted API routes."""
    run, dataset = run.resolve(), dataset.resolve()
    manifest = _read_json(dataset / "manifest.json")
    task_ids = manifest.get("task_ids")
    if (not isinstance(task_ids, list) or not task_ids or len(set(task_ids)) != len(task_ids)):
        raise ValueError("evaluation_manifest_identity_mismatch")
    excluded = excluded_task_ids(run, plan)
    if excluded.intersection(task_ids):
        raise ValueError("evaluation_task_exposure_overlap")
    records = [json.loads(line) for line in (dataset / "records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    evaluators = json.loads((dataset / "evaluator_view.json").read_text(encoding="utf-8"))
    agents = json.loads((dataset / "agent_view.json").read_text(encoding="utf-8"))
    if (len(records) != len(task_ids) or [row.get("task_id") for row in evaluators] != task_ids
            or [row.get("task_id") for row in agents] != task_ids):
        raise ValueError("evaluation_record_count_mismatch")
    if any(record["source"].get("source_case_key") != evaluator.get("provenance", {}).get("source_case_key")
           for record, evaluator in zip(records, evaluators, strict=True)):
        raise ValueError("evaluation_record_order_mismatch")
    root = run / "test_eval"
    root.mkdir(parents=True, exist_ok=True)
    task_manifest = {"schema_version": 1, "task_ids": task_ids}
    task_path = root / "task_manifest.json"
    if task_path.exists():
        if _read_json(task_path) != task_manifest:
            raise ValueError("existing_test_task_manifest_differs")
    else:
        write_json(task_path, task_manifest)
    test_plan = {
        "schema_version": EVALUATION_SCHEMA,
        "source_run": str(run),
        "source_run_plan_sha256": sha256(run / "run_plan.json"),
        "dataset": str(dataset),
        "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
        "records_sha256": sha256(dataset / "records.jsonl"),
        "agent_view_sha256": sha256(dataset / "agent_view.json"),
        "evaluator_view_sha256": sha256(dataset / "evaluator_view.json"),
        "task_manifest_sha256": sha256(task_path),
        "task_count": len(task_ids),
        "excluded_task_ids": sorted(excluded),
        "frozen_harness": plan["frozen_harness"],
        "frozen_harness_manifest_sha256": sha256(run / "harness_snapshot/manifest.json"),
        "runtime_api_config": plan["api_config_file"],
        "runtime_api_config_sha256": plan["api_config_sha256"],
        "api_identities": plan["api_identities"],
        "parent_checkpoint": plan.get("parent_checkpoint"),
    }
    plan_path = root / "test_plan.json"
    if plan_path.exists():
        if _read_json(plan_path) != test_plan:
            raise ValueError("existing_test_plan_differs")
    else:
        write_json(plan_path, test_plan)
    return root, task_ids


def verify_evaluation_inputs(root: Path, dataset: Path) -> None:
    pinned = _read_json(root / "test_plan.json")
    for field, path in (
        ("dataset_manifest_sha256", dataset / "manifest.json"),
        ("records_sha256", dataset / "records.jsonl"),
        ("agent_view_sha256", dataset / "agent_view.json"),
        ("evaluator_view_sha256", dataset / "evaluator_view.json"),
        ("task_manifest_sha256", root / "task_manifest.json"),
    ):
        if sha256(path) != pinned.get(field):
            raise ValueError(f"test_input_changed:{field}")


def evaluation_complete(epoch_root: Path, task_ids: list[str], plan: dict[str, Any], *, epoch: int) -> bool:
    """Verify a full ordered evaluation trajectory before declaring its metrics final."""
    cases = epoch_root / "cases.jsonl"
    if not cases.is_file():
        return _incomplete_evaluation(epoch_root)
    rows = [json.loads(line) for line in cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    observed = [row.get("task_id") for row in rows]
    if len(observed) != len(set(observed)) or observed != task_ids[:len(observed)]:
        raise RuntimeError(f"evaluation_not_unique_manifest_prefix:epoch_{epoch}")
    if len(rows) != len(task_ids):
        return _incomplete_evaluation(epoch_root)
    models = judge_models(plan)
    skipped = []
    for ordinal, row in enumerate(rows, 1):
        reason = _skip_reason(row, models)
        _validate_case_artifacts(epoch_root, ordinal=ordinal, row=row, skipped=reason is not None)
        if reason is not None:
            skipped.append({
                "ordinal": ordinal, "task_id": row.get("task_id"),
                "source": row.get("source"), "reason": reason,
            })
    return _finalize_evaluation(epoch_root, epoch, rows, skipped, models)


def evaluate_checkpoint(run: Path, *, epoch: int, dataset: Path,
                        device: str = "0", port: int = 18201, python: str = sys.executable) -> Path:
    """Evaluate one selected checkpoint on an intact task stream."""
    import fcntl
    from .pipeline import Logged, ProcessSupervisor, wait_ready

    run, dataset = run.resolve(), dataset.resolve()
    plan, config = load_run(run)
    if not 0 <= epoch <= int(config["epochs"]):
        raise ValueError("epoch_out_of_range")
    if not device.isdecimal() or not 1 <= port <= 65535:
        raise ValueError("invalid_device_or_port")
    adapter = adapter_for_epoch(run, plan, 0) if epoch == 0 else run / "checkpoints" / f"epoch_{epoch}"
    if adapter is not None:
        verify_checkpoint(adapter, expected_epoch=plan["parent_epoch"] if epoch == 0 else epoch,
                          expected_identities=None if epoch == 0 else checkpoint_identities(plan))
    root = run / "test_eval"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root, task_ids = prepare_evaluation(run, plan, dataset=dataset)
        verify_evaluation_inputs(root, dataset)
        output = root / "runs" / f"epoch_{epoch}"
        if evaluation_complete(output, task_ids, plan, epoch=epoch):
            return output
        command = evaluation_command(run, plan, epoch=epoch, port=port, python=python,
                                     dataset=dataset,
                                     task_manifest=root / "task_manifest.json", output=output)
        with Logged(run, f"evaluation_epoch_{epoch}_guard.log") as server_log, \
                Logged(run, f"evaluation_epoch_{epoch}_runner.log") as runner_log, \
                ProcessSupervisor() as processes:
            server = processes.spawn([python, "-m", "GuardVPO.serve",
                            "--run-dir", str(run), "--epoch", str(epoch), "--port", str(port),
                            "--device", device, "--audit-dir", str(output / "guard_audit")],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=device), log=server_log)
            try:
                wait_ready(port, plan["api_identities"]["guard"]["model"], server)
                collector = processes.spawn(command, env=os.environ.copy(), log=runner_log)
                try:
                    if collector.wait():
                        raise RuntimeError("evaluation_runner_failed")
                finally:
                    processes.stop(collector)
            finally:
                processes.stop(server)
        if not evaluation_complete(output, task_ids, plan, epoch=epoch):
            raise RuntimeError("evaluation_incomplete")
        return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a selected Guard checkpoint with a frozen Harness.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--port", type=int, default=18201)
    args = parser.parse_args()
    output = evaluate_checkpoint(args.run_dir, epoch=args.epoch, dataset=args.dataset,
                                 device=args.device, port=args.port)
    print(json.dumps({"output": str(output), "metrics": str(output / "metrics_validated.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
