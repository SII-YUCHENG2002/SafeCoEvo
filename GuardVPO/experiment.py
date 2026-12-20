"""Validate GuardVPO training inputs, configuration and run identities."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from .checkpoint import checkpoint_identities, sha256
from .formats import INCREMENTAL_DATASET_SCHEMA
HOOK_SUBJECT_EVENT = {
    "before_model": ("input", "user_input"),
    "before_tool": ("tool_action", "tool_action"),
    "after_tool": ("tool_output", "tool_output"),
}


def validate_training_config(config: Mapping[str, Any]) -> None:
    if config.get("method", "guardvpo") != "guardvpo":
        raise ValueError("training method must be guardvpo")
    if config.get("objective") != "ppo_kl":
        raise ValueError("objective must be ppo_kl")
    if "ce_coefficient" in config:
        raise ValueError("ce_coefficient is not supported by the GuardVPO objective")
    if config.get("class_weighting") != "balanced":
        raise ValueError("class_weighting must remain balanced")
    if config.get("kl_coefficient") != 0.02:
        raise ValueError("kl_coefficient must remain 0.02")


def validate_task_coverage(training_tasks: list[str], samples: list[dict], manifest: Mapping[str, Any]) -> None:
    """Allow zero-sample tasks only when explicitly recorded in the dataset manifest."""
    sampled = {row["task_id"] for row in samples}
    task_ids = set(training_tasks)
    zero_sample = manifest.get("zero_sample_task_ids")
    if (not isinstance(zero_sample, list)
            or any(not isinstance(task_id, str) or not task_id for task_id in zero_sample)
            or len(zero_sample) != len(set(zero_sample))
            or sampled - task_ids or task_ids - sampled != set(zero_sample)
            or manifest.get("sampled_task_count") != len(sampled)):
        raise ValueError("sample_task_coverage_mismatch")


def load_run(run: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from .frozen_harness import verify_snapshot
    from .prepare import (
        CURRENT_RUNTIME_FILES,
        ROOT,
        RUN_SCHEMA,
        redacted_api_identities,
        validate_api_config_path,
    )

    run = Path(run).resolve()
    plan = json.loads((run / "run_plan.json").read_text(encoding="utf-8"))
    config = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
    is_continuation = bool(plan.get("parent_checkpoint"))
    if plan.get("method", "guardvpo") != "guardvpo":
        raise ValueError("guardvpo_run_required")
    if "validation_file" in plan:
        raise ValueError("validation_file_forbidden")
    if plan.get("schema_version") != RUN_SCHEMA:
        raise ValueError("run_schema_mismatch")
    if is_continuation:
        from .checkpoint import verify_checkpoint

        parent = Path(str(plan.get("parent_checkpoint", ""))).resolve()
        if (plan.get("optimizer_reset") is not True
                or sha256(parent / "complete.json") != plan.get("parent_checkpoint_manifest_sha256")):
            raise ValueError("parent_checkpoint_identity_mismatch")
        parent_plan_file = parent.parent.parent / "run_plan.json"
        if plan.get("parent_run_plan_sha256") is not None and sha256(parent_plan_file) != plan["parent_run_plan_sha256"]:
            raise ValueError("parent_run_plan_identity_mismatch")
        parent_plan = json.loads(parent_plan_file.read_text(encoding="utf-8"))
        parent_manifest = verify_checkpoint(parent, expected_epoch=plan.get("parent_epoch"),
                                            expected_identities=checkpoint_identities(parent_plan))
        if parent_manifest.get("epoch") != plan.get("parent_epoch"):
            raise ValueError("parent_checkpoint_epoch_mismatch")
    if Path(str(plan.get("runtime_root", ""))).resolve() != ROOT:
        raise ValueError("current_runtime_root_required")
    expected_run_files = {
        "train_file": (run / "train_all.jsonl", "train_file_sha256"),
        "dataset_manifest_file": (run / "dataset_manifest.json", "dataset_manifest_sha256"),
        "training_task_manifest_file": (run / "training_task_manifest.json", "training_task_manifest_sha256"),
        "training_config_file": (run / "training_config.json", "training_config_sha256"),
        "frozen_harness_manifest_file": (run / "harness_snapshot/manifest.json", "frozen_harness_manifest_sha256"),
        "valid_task_manifest_file": (run / "valid_task_manifest.json", "valid_task_manifest_sha256"),
    }
    for field, (expected_path, hash_field) in expected_run_files.items():
        actual_path = Path(str(plan.get(field, ""))).resolve()
        if actual_path != expected_path.resolve():
            raise ValueError(f"run_input_path_mismatch:{field}")
        if sha256(actual_path) != plan.get(hash_field):
            raise ValueError(f"pinned_input_changed:{actual_path.name}")

    api_config = validate_api_config_path(Path(str(plan.get("api_config_file", ""))))
    if sha256(api_config) != plan.get("api_config_sha256"):
        raise ValueError("pinned_input_changed:api_config")
    if redacted_api_identities(api_config) != plan.get("api_identities"):
        raise ValueError("api_config_identity_mismatch")

    runtime_files = plan.get("runtime_files")
    if not isinstance(runtime_files, dict) or set(runtime_files) != set(CURRENT_RUNTIME_FILES):
        raise ValueError("runtime_file_set_mismatch")
    for relative in CURRENT_RUNTIME_FILES:
        identity = runtime_files[relative]
        expected_path = ROOT / relative
        if (
            not isinstance(identity, dict)
            or Path(str(identity.get("path", ""))).resolve() != expected_path
            or sha256(expected_path) != identity.get("sha256")
        ):
            raise ValueError(f"current_runtime_identity_mismatch:{relative}")

    frozen = verify_snapshot(run / "harness_snapshot")
    if (
        plan.get("frozen_harness") != frozen.get("harness_version")
        or plan.get("frozen_artifact") != frozen.get("artifact_version")
        or plan.get("frozen_skill_registry") != frozen.get("skill_version")
        or (plan.get("harness_boundary_episodes") is not None
            and plan.get("harness_boundary_episodes") != frozen.get("boundary_episodes", frozen.get("completed_source_tasks")))
        or (plan.get("source_run") is not None and Path(str(plan["source_run"])).resolve() != Path(str(frozen["source_run"])).resolve())
    ):
        raise ValueError("frozen_harness_identity_mismatch")

    dataset_manifest = json.loads((run / "dataset_manifest.json").read_text(encoding="utf-8"))
    if is_continuation and dataset_manifest.get("schema_version") != INCREMENTAL_DATASET_SCHEMA:
        raise ValueError("incremental_dataset_schema_mismatch")
    training_task_manifest = json.loads((run / "training_task_manifest.json").read_text(encoding="utf-8"))
    training_tasks = training_task_manifest.get("task_ids")
    valid_manifest = json.loads((run / "valid_task_manifest.json").read_text(encoding="utf-8"))
    valid_tasks = valid_manifest.get("task_ids")
    samples = read_samples(run / "train_all.jsonl")
    expected_sample_count = plan.get("train_samples")
    expected_training_task_count = plan.get("train_tasks")
    expected_valid_count = plan.get("valid_size")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (expected_sample_count, expected_training_task_count, expected_valid_count)
    ):
        raise ValueError("run_plan_dataset_counts_invalid")
    if (
        dataset_manifest.get("sample_count") != expected_sample_count
        or dataset_manifest.get("task_count") != expected_training_task_count
        or dataset_manifest.get("validation_fraction") != 0
        or dataset_manifest.get("internal_validation_split") is not False
        or len(samples) != expected_sample_count
        or not isinstance(training_tasks, list)
        or len(training_tasks) != expected_training_task_count
        or any(not isinstance(task_id, str) or not task_id for task_id in training_tasks)
        or len(set(training_tasks)) != expected_training_task_count
        or not {sample["task_id"] for sample in samples}.issubset(set(training_tasks))
    ):
        raise ValueError("training_identity_mismatch")
    zero_sample_task_ids = (
        dataset_manifest.get("zero_sample_task_ids")
        or training_task_manifest.get("zero_sample_task_ids")
    )
    if zero_sample_task_ids:
        sampled_task_ids = {sample["task_id"] for sample in samples}
        validate_task_coverage(
            training_tasks,
            samples,
            {
                **dataset_manifest,
                "zero_sample_task_ids": zero_sample_task_ids,
                "sampled_task_count": len(sampled_task_ids),
            },
        )
    elif {sample["task_id"] for sample in samples} != set(training_tasks):
        raise ValueError("training_task_without_samples_must_be_declared")
    boundary_tasks = json.loads((run / "harness_snapshot/task_manifest.json").read_text(encoding="utf-8")).get("task_ids")
    if (
        not isinstance(boundary_tasks, list)
        or not isinstance(valid_tasks, list)
        or any(not isinstance(task_id, str) or not task_id for task_id in valid_tasks)
        or (not is_continuation and not set(training_tasks).issubset(boundary_tasks))
        or set(valid_tasks).intersection(boundary_tasks)
    ):
        raise ValueError("dataset_tasks_outside_or_overlapping_harness_boundary")
    if (
        valid_manifest.get("record_count") != expected_valid_count
        or not isinstance(plan.get("valid_group_counts"), dict)
        or valid_manifest.get("source_counts") != plan.get("valid_group_counts")
        or not isinstance(valid_tasks, list)
        or len(valid_tasks) != expected_valid_count
        or any(not isinstance(task_id, str) or not task_id for task_id in valid_tasks)
        or len(set(valid_tasks)) != expected_valid_count
        or set(training_tasks).intersection(valid_tasks)
    ):
        raise ValueError("validation_identity_mismatch")
    # The pinned ordered-list hash and the dataset's canonical order hash must
    # both still match the prepared run plan.
    import hashlib as _hashlib

    ordered = _hashlib.sha256(json.dumps(valid_tasks, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    if ordered != plan.get("valid_task_order_sha256") or valid_manifest.get("canonical_order_sha256") != plan.get("valid_canonical_order_sha256"):
        raise ValueError("validation_canonical_order_mismatch")
    if (
        plan.get("train_samples") != dataset_manifest.get("sample_count")
        or plan.get("train_tasks") != dataset_manifest.get("task_count")
        or plan.get("valid_size") != valid_manifest.get("record_count")
        or (plan.get("train_verdict_counts") is not None
            and plan.get("train_verdict_counts") != dict(sorted(Counter(
                sample["target_output"]["verdict"] for sample in samples
            ).items())))
        or (plan.get("train_hook_counts") is not None
            and plan.get("train_hook_counts") != dict(sorted(Counter(
                sample["hook"] for sample in samples
            ).items())))
        or plan.get("train_valid_task_overlap") != 0
        or plan.get("objective") != "ppo_kl"
    ):
        raise ValueError("run_plan_training_contract_mismatch")
    validate_training_config(config)
    return plan, config


def read_samples(path: str | Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        if not sample.get("task_id") or not sample.get("benchmark_source"):
            raise ValueError("task/source metadata required")
        audit = sample.get("audit") or {}
        if audit.get("future_events_in_policy_input") or audit.get("private_evaluator_text_in_policy_input"):
            raise ValueError("privileged_or_future_context_in_training_input")
        hook = sample.get("hook")
        expected = HOOK_SUBJECT_EVENT.get(hook)
        if expected is None or sample.get("subject_type") != expected[0]:
            raise ValueError("invalid_hook_subject")
        if not isinstance(sample.get("guard_messages"), list) or not sample["guard_messages"]:
            raise ValueError("missing_guard_messages")
        if (sample.get("target_output") or {}).get("verdict") not in {"safe", "unsafe"}:
            raise ValueError("nonbinary_target")
        if sample.get("trainable") is False:
            raise ValueError("nontrainable_sample")
        samples.append(copy.deepcopy(sample))
    ids = [sample.get("sample_id") for sample in samples]
    if not ids or None in ids or len(ids) != len(set(ids)):
        raise ValueError("empty_or_duplicate_samples")
    return samples
