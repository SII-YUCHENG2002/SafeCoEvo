"""Trace task exposure through the frozen Harness and all Guard training rounds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .checkpoint import checkpoint_identities, sha256, verify_checkpoint


def _object(path: Path, expected_hash: Any) -> dict[str, Any]:
    if not isinstance(expected_hash, str) or sha256(path) != expected_hash:
        raise ValueError(f"task_exposure_input_changed:{path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"task_exposure_object_required:{path.name}")
    return value


def _tasks(value: Mapping[str, Any]) -> set[str]:
    tasks = value.get("task_ids")
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(task, str) or not task for task in tasks)
            or len(tasks) != len(set(tasks))):
        raise ValueError("task_exposure_task_manifest_invalid")
    return set(tasks)


def excluded_task_ids(run: Path, plan: Mapping[str, Any]) -> set[str]:
    """Fail closed if any ancestor's pinned training or Harness history is missing."""
    excluded: set[str] = set()
    visited: set[Path] = set()
    current = run.resolve()
    while True:
        if current in visited:
            raise ValueError("task_exposure_parent_cycle")
        visited.add(current)
        for name, hash_field in (
            ("training_task_manifest.json", "training_task_manifest_sha256"),
            ("valid_task_manifest.json", "valid_task_manifest_sha256"),
        ):
            excluded.update(_tasks(_object(current / name, plan.get(hash_field))))
        snapshot = current / "harness_snapshot"
        manifest = _object(snapshot / "manifest.json", plan.get("frozen_harness_manifest_sha256"))
        excluded.update(_tasks(_object(
            snapshot / "task_manifest.json", (manifest.get("files") or {}).get("task_manifest.json"),
        )))
        if not plan.get("parent_checkpoint"):
            return excluded
        parent = Path(plan["parent_checkpoint"]).resolve()
        if parent.parent.name != "checkpoints" or sha256(parent / "complete.json") != plan.get("parent_checkpoint_manifest_sha256"):
            raise ValueError("task_exposure_parent_checkpoint_changed")
        parent_run = parent.parent.parent
        plan_path = parent_run / "run_plan.json"
        parent_hash = plan.get("parent_run_plan_sha256")
        if parent_hash is not None and sha256(plan_path) != parent_hash:
            raise ValueError("task_exposure_parent_run_changed")
        parent_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if not isinstance(parent_plan, dict):
            raise ValueError("task_exposure_parent_plan_invalid")
        verify_checkpoint(parent, expected_epoch=plan.get("parent_epoch"),
                          expected_identities=checkpoint_identities(parent_plan))
        current, plan = parent_run, parent_plan
