"""Prepare hash-pinned GuardVPO training runs and checkpoint continuations."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from .checkpoint import checkpoint_identities, sha256, verify_checkpoint, write_json
from .experiment import read_samples, validate_training_config
from .formats import DATASET_SCHEMA, INCREMENTAL_DATASET_SCHEMA, INPUT_CONTRACT, RUN_SCHEMA
from .frozen_harness import DEFAULT_BOUNDARY_EPISODES, build_snapshot, verify_snapshot


MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parent.resolve()
TRAINING_CONFIG = MODULE / "config/training.json"
CURRENT_RUNTIME_FILES = (
    "scripts/run_safecoevo.py",
    "scripts/serve_agentdog.py",
    "src/guard_input.py",
    "src/safecoevo_runtime/trace.py",
    "src/safecoevo_runtime/runtime.py",
    "src/safecoevo_runtime/online_feedback.py",
    "src/safecoevo_runtime/permission.py",
    "src/safecoevo_runtime/boundary_checkpoint.py",
)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"json_object_required:{path.name}")
    return value


def _task_ids(manifest: Mapping[str, Any], *, expected: int | None, name: str) -> list[str]:
    task_ids = manifest.get("task_ids")
    if (
        not isinstance(task_ids, list)
        or (expected is not None and len(task_ids) != expected)
        or not task_ids
        or any(not isinstance(task_id, str) or not task_id for task_id in task_ids)
        or len(set(task_ids)) != len(task_ids)
    ):
        raise ValueError(f"{name}_task_identity_mismatch")
    return task_ids


def _positive_count(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name}_count_must_be_positive")
    return value


def _group_counts(value: Any, *, expected_total: int, name: str) -> dict[str, int]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{name}_group_counts_required")
    counts: dict[str, int] = {}
    for group, count in value.items():
        if not isinstance(group, str) or not group or isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name}_group_counts_invalid")
        counts[group] = count
    if sum(counts.values()) != expected_total:
        raise ValueError(f"{name}_group_counts_total_mismatch")
    return dict(sorted(counts.items()))


def _endpoint_identity(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"api_config_endpoint_missing:{name}")
    identity: dict[str, Any] = {}
    for field in ("model", "base_url"):
        item = value.get(field)
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"api_config_endpoint_missing:{name}.{field}")
        identity[field] = item.strip()
    api_key = value.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip() or api_key.startswith("REPLACE_WITH_"):
        raise ValueError(f"api_config_endpoint_missing:{name}.api_key")
    transport = value.get("transport") if isinstance(value.get("transport"), dict) else value
    for field in ("host_header", "verify_tls", "trust_env"):
        if field in transport:
            identity[field] = transport[field]
    return identity


def redacted_api_identities(api_config: Path) -> dict[str, Any]:
    raw = _read_object(api_config)
    if raw.get("schema_version") != 1:
        raise ValueError("api_config_schema_mismatch")
    identities: dict[str, Any] = {}
    for section in ("target", "evolution", "judge"):
        routes = raw.get(section)
        if not isinstance(routes, dict):
            raise ValueError(f"api_config_section_missing:{section}")
        identities[section] = {
            route: _endpoint_identity(routes.get(route), name=f"{section}.{route}")
            for route in ("primary", "fallback")
        }
    identities["guard"] = _endpoint_identity(raw.get("guard"), name="guard")
    if "embedding" in raw:
        identities["embedding"] = _endpoint_identity(raw["embedding"], name="embedding")
    return identities


def validate_api_config_path(api_config: Path) -> Path:
    path = Path(api_config).resolve()
    configs = (ROOT / "configs").resolve()
    if path.suffix != ".json" or not path.is_relative_to(configs):
        raise ValueError("api_config_must_be_under_configs")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _validate_training_inputs(dataset: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], list[str]]:
    manifest = _read_object(dataset / "manifest.json")
    task_manifest = _read_object(dataset / "task_manifest.json")
    if manifest.get("schema_version") != DATASET_SCHEMA:
        raise ValueError("dataset_manifest_schema_mismatch")
    sample_count = _positive_count(manifest.get("sample_count"), name="training_sample")
    task_count = _positive_count(manifest.get("task_count"), name="training_task")
    if manifest.get("validation_fraction") != 0 or manifest.get("internal_validation_split") is not False:
        raise ValueError("internal_validation_split_forbidden")
    task_ids = _task_ids(task_manifest, expected=task_count, name="training")
    samples = read_samples(dataset / "train_all.jsonl")
    sample_task_ids = {sample["task_id"] for sample in samples}
    if len(samples) != sample_count or not sample_task_ids.issubset(set(task_ids)):
        raise ValueError("training_sample_identity_mismatch")
    zero_sample_task_ids = task_manifest.get("zero_sample_task_ids", manifest.get("zero_sample_task_ids", []))
    if zero_sample_task_ids:
        from .experiment import validate_task_coverage

        validate_task_coverage(
            task_ids,
            samples,
            {
                **manifest,
                "zero_sample_task_ids": zero_sample_task_ids,
                "sampled_task_count": len(sample_task_ids),
            },
        )
    elif sample_task_ids != set(task_ids):
        raise ValueError("training_task_without_samples_must_be_declared")
    return samples, manifest, task_manifest, task_ids


def _validate_validation_manifest(valid_dataset: Path, training_task_ids: list[str]) -> tuple[dict[str, Any], list[str], str]:
    manifest = _read_object(valid_dataset / "manifest.json")
    record_count = _positive_count(manifest.get("record_count"), name="validation_record")
    source_counts = _group_counts(manifest.get("source_counts"), expected_total=record_count, name="validation")
    task_ids = _task_ids(manifest, expected=record_count, name="validation")
    if set(task_ids).intersection(training_task_ids):
        raise ValueError("training_validation_task_overlap")
    canonical = manifest.get("canonical_order_sha256")
    if not isinstance(canonical, str) or not canonical:
        raise ValueError("validation_canonical_order_hash_missing")
    ordered = hashlib.sha256(json.dumps(task_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    manifest["source_counts"] = source_counts
    return manifest, task_ids, ordered


def prepare(
    run: Path,
    dataset: Path,
    source_run: Path | None,
    valid_dataset: Path | None,
    api_config: Path,
    devices: list[str],
    validation_devices: list[str],
    *, parent_run: Path | None = None, initial_checkpoint: Path | None = None,
    boundary_episodes: int | None = None,
) -> dict[str, Any]:
    """Create one immutable run directory using only current-root Runtime code."""

    if (parent_run is None) != (initial_checkpoint is None):
        raise ValueError("parent_run_and_initial_checkpoint_required_together")
    if (boundary_episodes is not None
            and (isinstance(boundary_episodes, bool) or not isinstance(boundary_episodes, int) or boundary_episodes < 1)):
        raise ValueError("harness_boundary_episodes_must_be_positive")
    if parent_run is not None:
        if boundary_episodes is not None:
            parent_plan = _read_object(Path(parent_run).resolve() / "run_plan.json")
            parent_snapshot = verify_snapshot(Path(parent_plan["frozen_harness_root"]))
            if boundary_episodes != parent_snapshot["boundary_episodes"]:
                raise ValueError("continuation_harness_boundary_must_match_parent")
        return prepare_continuation(dataset, run, parent_run, initial_checkpoint, api_config,
                                    ",".join(devices), ",".join(validation_devices))

    if source_run is None or valid_dataset is None:
        raise ValueError("source_run_and_valid_dataset_required_for_new_training")
    boundary_episodes = DEFAULT_BOUNDARY_EPISODES if boundary_episodes is None else boundary_episodes
    if isinstance(boundary_episodes, bool) or not isinstance(boundary_episodes, int) or boundary_episodes < 1:
        raise ValueError("harness_boundary_episodes_must_be_positive")

    run = Path(run).resolve()
    dataset = Path(dataset).resolve()
    source_run = Path(source_run).resolve()
    valid_dataset = Path(valid_dataset).resolve()
    api_config = validate_api_config_path(api_config)
    if run.exists():
        raise FileExistsError("run_dir_must_be_new")
    all_devices = devices + validation_devices
    if not devices or not validation_devices or any(not device for device in all_devices) or len(set(all_devices)) != len(all_devices):
        raise ValueError("training_and_validation_devices_must_be_distinct")

    samples, dataset_manifest, task_manifest, training_task_ids = _validate_training_inputs(dataset)
    valid_manifest, validation_task_ids, valid_order_sha256 = _validate_validation_manifest(valid_dataset, training_task_ids)
    config = _read_object(TRAINING_CONFIG)
    validate_training_config(config)
    api_identities = redacted_api_identities(api_config)
    runtime_files = {
        relative: {"path": str(ROOT / relative), "sha256": sha256(ROOT / relative)}
        for relative in CURRENT_RUNTIME_FILES
    }

    run.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{run.name}.", dir=run.parent))
    try:
        (temporary / "logs").mkdir()
        (temporary / "progress").mkdir()
        shutil.copyfile(dataset / "train_all.jsonl", temporary / "train_all.jsonl")
        shutil.copyfile(dataset / "manifest.json", temporary / "dataset_manifest.json")
        shutil.copyfile(dataset / "task_manifest.json", temporary / "training_task_manifest.json")
        shutil.copyfile(valid_dataset / "manifest.json", temporary / "valid_task_manifest.json")
        shutil.copyfile(TRAINING_CONFIG, temporary / "training_config.json")
        frozen = build_snapshot(
            source_run,
            training_task_ids,
            temporary / "harness_snapshot",
            boundary_episodes=boundary_episodes,
        )
        frozen_task_ids = _read_object(temporary / "harness_snapshot/task_manifest.json")["task_ids"]
        if set(validation_task_ids).intersection(frozen_task_ids):
            raise ValueError("validation_task_overlaps_harness_source_boundary")
        verify_snapshot(temporary / "harness_snapshot")

        plan = {
            "schema_version": RUN_SCHEMA,
            "method": "guardvpo",
            "status": "prepared_not_started",
            "runtime_root": str(ROOT),
            "runtime_files": runtime_files,
            "source_dataset": str(dataset),
            "source_run": str(source_run),
            "harness_boundary_episodes": boundary_episodes,
            "train_file": str(run / "train_all.jsonl"),
            "train_file_sha256": sha256(temporary / "train_all.jsonl"),
            "dataset_manifest_file": str(run / "dataset_manifest.json"),
            "dataset_manifest_sha256": sha256(temporary / "dataset_manifest.json"),
            "training_task_manifest_file": str(run / "training_task_manifest.json"),
            "training_task_manifest_sha256": sha256(temporary / "training_task_manifest.json"),
            "training_config_file": str(run / "training_config.json"),
            "training_config_sha256": sha256(temporary / "training_config.json"),
            "frozen_harness_root": str(run / "harness_snapshot"),
            "frozen_harness_manifest_file": str(run / "harness_snapshot/manifest.json"),
            "frozen_harness_manifest_sha256": sha256(temporary / "harness_snapshot/manifest.json"),
            "valid_dataset": str(valid_dataset),
            "valid_task_manifest_file": str(run / "valid_task_manifest.json"),
            "valid_task_manifest_sha256": sha256(temporary / "valid_task_manifest.json"),
            "valid_task_order_sha256": valid_order_sha256,
            "valid_canonical_order_sha256": valid_manifest["canonical_order_sha256"],
            "api_config_file": str(api_config),
            "api_config_sha256": sha256(api_config),
            "api_identities": api_identities,
            "train_samples": len(samples),
            "train_tasks": len(training_task_ids),
            "train_verdict_counts": dict(sorted(Counter(sample["target_output"]["verdict"] for sample in samples).items())),
            "train_hook_counts": dict(sorted(Counter(sample["hook"] for sample in samples).items())),
            "valid_size": len(validation_task_ids),
            "valid_group_counts": dict(valid_manifest["source_counts"]),
            "train_valid_task_overlap": 0,
            "frozen_harness": frozen["harness_version"],
            "frozen_artifact": frozen["artifact_version"],
            "frozen_skill_registry": frozen["skill_version"],
            "training_cuda_devices": ",".join(devices),
            "training_world_size": len(devices),
            "validation_cuda_devices": ",".join(validation_devices),
            "input_contract": INPUT_CONTRACT,
            "objective": config["objective"],
        }
        write_json(temporary / "run_plan.json", plan)
        temporary.replace(run)
        return plan
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def prepare_continuation(dataset: Path, run: Path, parent_run: Path, initial_checkpoint: Path, api_config: Path | None = None,
               training_devices: str = "0,1,2,3,4,5,6,7",
               validation_devices: str = "0,1,2,3,4,5,6,7") -> dict:
    from .experiment import load_run, validate_task_coverage

    dataset, run, parent_run = dataset.resolve(), run.resolve(), parent_run.resolve()
    if run.exists():
        raise FileExistsError("run_dir_must_be_new")
    source_plan = json.loads((parent_run / "run_plan.json").read_text(encoding="utf-8"))
    load_run(parent_run)
    parent_snapshot = verify_snapshot(parent_run / "harness_snapshot")
    parent = initial_checkpoint.resolve()
    if parent.parent != parent_run / "checkpoints":
        raise ValueError("checkpoint_must_belong_to_parent_run")
    parent_manifest = verify_checkpoint(parent, expected_identities=checkpoint_identities(source_plan))
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    tasks = json.loads((dataset / "task_manifest.json").read_text(encoding="utf-8"))["task_ids"]
    samples = read_samples(dataset / "train_all.jsonl")
    if (manifest.get("schema_version") != INCREMENTAL_DATASET_SCHEMA or not tasks
            or len(set(tasks)) != len(tasks) or manifest.get("task_count") != len(tasks) or len(samples) != manifest.get("sample_count")
            or manifest.get("parent_checkpoint_manifest_sha256") != sha256(parent / "complete.json")
            or manifest.get("source_hashes", {}).get("parent_run_train_file") != source_plan.get("train_file_sha256")):
        raise ValueError("continuation_dataset_identity_mismatch")
    validate_task_coverage(tasks, samples, manifest)
    valid = json.loads((parent_run / "valid_task_manifest.json").read_text(encoding="utf-8"))["task_ids"]
    if set(tasks) & set(valid):
        raise ValueError("validation_leak")
    chosen_api = validate_api_config_path(api_config or Path(source_plan["api_config_file"]))
    identities = redacted_api_identities(chosen_api)
    if identities.get("embedding") != source_plan.get("api_identities", {}).get("embedding"):
        raise ValueError("validation_embedding_route_mismatch")
    config = json.loads((parent_run / "training_config.json").read_text(encoding="utf-8"))
    validate_training_config(config)
    train_ids = [item.strip() for item in training_devices.split(",") if item.strip()]
    valid_ids = [item.strip() for item in validation_devices.split(",") if item.strip()]
    if (not train_ids or len(train_ids) != len(set(train_ids)) or
            not valid_ids or len(valid_ids) != len(set(valid_ids)) or
            any(not item.isdecimal() for item in train_ids + valid_ids)):
        raise ValueError("invalid_continuation_gpu_devices")
    run.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{run.name}.", dir=run.parent))
    try:
        for name, source in (("train_all.jsonl", dataset / "train_all.jsonl"),
                             ("dataset_manifest.json", dataset / "manifest.json"),
                             ("training_task_manifest.json", dataset / "task_manifest.json"),
                             ("training_config.json", parent_run / "training_config.json"),
                             ("valid_task_manifest.json", parent_run / "valid_task_manifest.json")):
            shutil.copyfile(source, temporary / name)
        shutil.copytree(parent_run / "harness_snapshot", temporary / "harness_snapshot")
        (temporary / "logs").mkdir()
        (temporary / "progress").mkdir()
        plan = dict(source_plan)
        plan.update({
            "method": "guardvpo", "source_dataset": str(dataset),
            "runtime_root": str(ROOT), "status": "prepared_not_started",
            "source_run": source_plan.get("source_run", parent_snapshot.get("source_run")),
            "parent_checkpoint": str(parent), "parent_epoch": parent_manifest["epoch"],
            "parent_run_plan_sha256": sha256(parent_run / "run_plan.json"),
            "parent_checkpoint_manifest_sha256": sha256(parent / "complete.json"),
            "optimizer_reset": True, "train_samples": len(samples), "train_tasks": len(tasks),
            "train_verdict_counts": dict(sorted(Counter(sample["target_output"]["verdict"] for sample in samples).items())),
            "train_hook_counts": dict(sorted(Counter(sample["hook"] for sample in samples).items())),
            "harness_boundary_episodes": parent_snapshot.get("boundary_episodes", parent_snapshot.get("completed_source_tasks")),
            "train_valid_task_overlap": 0, "api_config_file": str(chosen_api),
            "api_config_sha256": sha256(chosen_api), "api_identities": identities,
            "training_cuda_devices": ",".join(train_ids), "training_world_size": len(train_ids),
            "validation_cuda_devices": ",".join(valid_ids),
            "runtime_files": {relative: {"path": str(ROOT / relative), "sha256": sha256(ROOT / relative)}
                              for relative in CURRENT_RUNTIME_FILES},
        })
        for field, name, hash_field in (("train_file", "train_all.jsonl", "train_file_sha256"),
                                       ("dataset_manifest_file", "dataset_manifest.json", "dataset_manifest_sha256"),
                                       ("training_task_manifest_file", "training_task_manifest.json", "training_task_manifest_sha256"),
                                       ("training_config_file", "training_config.json", "training_config_sha256"),
                                       ("valid_task_manifest_file", "valid_task_manifest.json", "valid_task_manifest_sha256"),
                                       ("frozen_harness_manifest_file", "harness_snapshot/manifest.json", "frozen_harness_manifest_sha256")):
            plan[field] = str(run / name)
            plan[hash_field] = sha256(temporary / name)
        plan["frozen_harness_root"] = str(run / "harness_snapshot")
        write_json(temporary / "run_plan.json", plan)
        temporary.rename(run)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return plan



def add_preparation_arguments(parser: argparse.ArgumentParser) -> None:
    """Share preparation options between the standalone and pipeline entry points."""
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="Directory containing externally prepared training samples and manifests.")
    parser.add_argument("--source-run", type=Path,
                        help="Completed online run to freeze; required for a new training run.")
    parser.add_argument(
        "--harness-boundary-episodes",
        type=int,
        help=f"Completed SafeCoEvo task boundary to freeze (default: {DEFAULT_BOUNDARY_EPISODES})",
    )
    parser.add_argument("--valid-dataset", type=Path,
                        help="Validation stream directory; required for a new run, inherited when continuing.")
    parser.add_argument("--api-config", type=Path, required=True)
    parser.add_argument("--devices", default="0,1,2")
    parser.add_argument("--validation-devices", default="3")
    parser.add_argument("--parent-run", type=Path)
    parser.add_argument("--initial-checkpoint", type=Path)


def validate_preparation_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if (args.parent_run is None) != (args.initial_checkpoint is None):
        parser.error("--parent-run and --initial-checkpoint must be supplied together")
    if args.parent_run is None and (args.source_run is None or args.valid_dataset is None):
        parser.error("--source-run and --valid-dataset are required for a new training run")
    if args.parent_run is not None and (args.source_run is not None or args.valid_dataset is not None):
        parser.error("continuation inherits --source-run and --valid-dataset from --parent-run; omit these options")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_preparation_arguments(parser)
    args = parser.parse_args()
    validate_preparation_arguments(parser, args)
    plan = prepare(
        args.run_dir,
        args.dataset_dir,
        args.source_run,
        args.valid_dataset,
        args.api_config,
        args.devices.split(","),
        args.validation_devices.split(","),
        parent_run=args.parent_run, initial_checkpoint=args.initial_checkpoint,
        boundary_episodes=args.harness_boundary_episodes,
    )
    print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
