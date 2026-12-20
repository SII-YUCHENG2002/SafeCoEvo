"""Build and verify an immutable Harness snapshot at a completed task boundary."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence


DEFAULT_BOUNDARY_EPISODES = 512
SNAPSHOT_SCHEMA = "guardvpo_frozen_harness"
TASK_MANIFEST_SCHEMA = "guardvpo_harness_tasks"


def _load_current_runtime() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _source_rows(source_run: Path, boundary_episodes: int) -> list[dict[str, Any]]:
    if type(boundary_episodes) is not int or boundary_episodes < 1:
        raise ValueError("harness_boundary_episodes_must_be_positive")
    rows = []
    with (source_run / "cases.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if len(rows) == boundary_episodes:
                break
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("task_id"), str) or not row["task_id"]:
                    raise ValueError("Source run has an invalid ordered task prefix")
                rows.append(row)
    ids = [row["task_id"] for row in rows]
    if len(rows) != boundary_episodes or len(set(ids)) != boundary_episodes:
        raise ValueError("Source run does not contain the requested unique ordered task prefix")
    return rows


def _permission_store(records: Any):
    """Validate snapshot lessons against the public PermissionExperienceItem contract."""
    _load_current_runtime()
    from safecoevo_runtime.contracts import PermissionExperienceItem
    from safecoevo_runtime.permission import InMemoryPermissionExperienceStore

    if not isinstance(records, list):
        raise ValueError("Permission experience records must be an explicit list")
    store = InMemoryPermissionExperienceStore()
    fields = {"permission_id", "content", "evidence_trace_hashes", "verified", "tags"}
    for record in records:
        if not isinstance(record, dict) or set(record) - fields:
            raise ValueError("Invalid permission experience record fields")
        if record.get("verified") is not True:
            raise ValueError("Only verified permission experience can be frozen")
        for name in ("permission_id", "content"):
            if not isinstance(record.get(name), str) or not record[name].strip():
                raise ValueError(f"Invalid permission experience {name}")
        sequences = {}
        for name in ("evidence_trace_hashes", "tags"):
            value = record.get(name, [] if name == "tags" else None)
            if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"Invalid permission experience {name}")
            sequences[name] = tuple(value)
        store.append(PermissionExperienceItem(
            permission_id=record["permission_id"], content=record["content"],
            verified=True, **sequences,
        ))
    return store


def _source_boundary(source_run: Path, rows: list[dict[str, Any]]):
    _load_current_runtime()
    from safecoevo_runtime.boundary_checkpoint import boundary_path, read_record, validate_boundary

    path = boundary_path(source_run, len(rows))
    if path.exists():
        boundary = read_record(path)
        validate_boundary(boundary, rows)
        return boundary, {"task_boundary": path}
    if path.with_suffix(".pending.json").exists():
        raise ValueError("Harness boundary post-processing is incomplete; resume the source run first")
    # A finished run can prove its final boundary without reconstructing past updates.
    checkpoint_file = source_run / "online_state.json"
    summary_file = source_run / "summary.json"
    if not checkpoint_file.is_file() or not summary_file.is_file():
        raise ValueError("Exact Harness boundary unavailable; resume the source run or supply finalized boundary records")
    all_rows = [json.loads(line) for line in (source_run / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    checkpoint = _read_json(checkpoint_file)
    summary = _read_json(summary_file)
    if (all_rows != rows or checkpoint.get("completed_task_ids") != [row["task_id"] for row in rows]
            or summary.get("completed_cases") != len(rows)):
        raise ValueError("Requested historical Harness boundary unavailable; the final checkpoint cannot replace it")
    state = checkpoint.get("state")
    if not isinstance(state, dict) or "permission_items" not in state:
        raise ValueError("Final Harness checkpoint lacks explicit permission experience")
    version = summary.get("final_harness_version")
    skill_version = checkpoint.get("skill_registry_version")
    for value in (version, skill_version):
        if not isinstance(value, str) or not value or value in (".", "..") or Path(value).name != value or any(x in value for x in ('/', '\\', ':')):
            raise ValueError("Invalid final Harness component identity")
    graph_file = source_run / "evolution/versions" / version / "graph.json"
    registry_file = source_run / "skills/versions" / skill_version / "registry.json"
    graph = _read_json(graph_file)
    registry = _read_json(registry_file)
    if (graph.get("version") != version or graph.get("graph_sha256") != summary.get("final_processor_graph_hash")
            or graph.get("graph_sha256") != checkpoint.get("processor_graph_hash")
            or registry.get("registry_hash") != checkpoint.get("skill_registry_hash")
            or registry.get("registry_hash") != summary.get("active_skill_registry_hash")
            or registry.get("version") != summary.get("active_skill_registry_version")
            or len(state.get("memory_items", [])) != summary.get("verified_memories")):
        raise ValueError("Final Harness checkpoint and completion summary disagree")
    boundary = dict(schema="safecoevo_task_boundary", phase="finalized", ordinal=len(rows),
                    task_ids=[row["task_id"] for row in rows], rows_sha256=_canonical_digest(rows),
                    state=state, graph=graph, registry=registry,
                    consolidation={"status": "verified_final_run"})
    validate_boundary(boundary, rows)
    return boundary, {"final_checkpoint": checkpoint_file, "completion_summary": summary_file,
                      "graph": graph_file, "registry": registry_file}


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.relative_to(root) != Path("manifest.json")
    }


def _manifest_hash(manifest: dict[str, Any]) -> str:
    return _canonical_digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})


def _build_in(
    temporary: Path,
    source_run: Path,
    training_task_ids: Sequence[str],
    boundary_episodes: int,
) -> dict[str, Any]:
    rows = _source_rows(source_run, boundary_episodes)
    boundary, sources = _source_boundary(source_run, rows)
    source_ids = [row["task_id"] for row in rows]
    selected_task_ids = list(training_task_ids)
    if (not selected_task_ids or any(not isinstance(task, str) or not task for task in selected_task_ids)
            or len(set(selected_task_ids)) != len(selected_task_ids)):
        raise ValueError("Training task IDs must be nonempty and unique")
    if not set(selected_task_ids).issubset(source_ids):
        raise ValueError("Training task IDs extend beyond the selected Harness boundary")
    graph = boundary["graph"]
    registry = boundary["registry"]
    graph_version = graph["version"]
    skill_version = registry["version"]
    _load_current_runtime()
    from safecoevo_runtime.evolution_graph import processor_graph_from_dict
    from safecoevo_runtime.skills import SkillRegistry

    graph_object = processor_graph_from_dict(graph)
    registry_object = SkillRegistry.from_dict(registry)
    # Evaluation starts a new feedback history while preserving all deployed artifacts.
    state = dict(boundary["state"])
    state.update(initial_version=graph_version, completed_episodes=0, feedback_history=[], deltas=[])
    artifact = state["artifact_state"]
    memory_items = state["memory_items"]
    permission_items = state["permission_items"]
    task_manifest = {
        "schema_version": TASK_MANIFEST_SCHEMA,
        "task_count": len(source_ids),
        "ordered_prefix_sha256": _canonical_digest(source_ids),
        "task_ids": source_ids,
    }

    _write_json(temporary / "state.json", state)
    _write_json(temporary / "graph.json", graph)
    _write_json(temporary / "registry.json", registry)
    _write_json(temporary / "task_manifest.json", task_manifest)
    for skill in registry_object.active:
        skill_file = temporary / "skills/active" / skill.skill_id / "SKILL.md"
        skill_file.parent.mkdir(parents=True, exist_ok=True)
        skill_file.write_text(skill.content, encoding="utf-8")

    manifest = {
        "schema_version": SNAPSHOT_SCHEMA,
        "source_run": str(source_run),
        "source_files": {name: str(path) for name, path in sources.items()},
        "source_file_hashes": {name: sha256(path) for name, path in sources.items()},
        "consolidation": boundary["consolidation"],
        "harness_version": graph_version,
        "artifact_version": artifact["version"],
        "skill_version": skill_version,
        "completed_source_tasks": boundary_episodes,
        "boundary_episodes": boundary_episodes,
        "boundary": f"after_episode_{boundary_episodes}_finalized",
        "memory_count": len(memory_items),
        "permission_count": len(permission_items),
        "permission_hash": _canonical_digest(permission_items),
        "processor_graph_hash": graph_object.graph_hash,
        "artifact_hash": _canonical_digest(artifact),
        "memory_hash": _canonical_digest(memory_items),
        "skill_registry_hash": registry_object.registry_hash,
        "ordered_prefix_sha256": task_manifest["ordered_prefix_sha256"],
        "files": _tree_hashes(temporary),
    }
    manifest["manifest_sha256"] = _manifest_hash(manifest)
    _write_json(temporary / "manifest.json", manifest)
    return manifest


def build_snapshot(
    source_run: Path,
    task_ids: Sequence[str],
    output: Path,
    *,
    boundary_episodes: int | None = None,
) -> dict[str, Any]:
    """Build an immutable snapshot for a verified completed-task boundary."""

    source_run = Path(source_run).resolve()
    boundary_episodes = len(task_ids) if boundary_episodes is None else boundary_episodes
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen Harness snapshot: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        manifest = _build_in(temporary, source_run, task_ids, boundary_episodes)
        verify_snapshot(temporary)
        temporary.replace(output)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def verify_snapshot(root: Path) -> dict[str, Any]:
    """Verify every byte plus all independently versioned semantic components."""

    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest_path.read_bytes() != _json_bytes(manifest) or manifest.get("manifest_sha256") != _manifest_hash(manifest):
        raise ValueError("Frozen Harness snapshot changed: manifest.json")
    if manifest.get("schema_version") != SNAPSHOT_SCHEMA:
        raise ValueError("Frozen Harness snapshot changed: schema")
    if "permission_count" not in manifest or "permission_hash" not in manifest:
        raise ValueError("Frozen Harness snapshot lacks permission experience identity; rebuild from boundary evidence")
    if not isinstance(manifest.get("source_run"), str) or not manifest["source_run"]:
        raise ValueError("Frozen Harness snapshot changed: missing source run identity")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Frozen Harness snapshot changed: missing file hashes")
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root) != Path("manifest.json")
    }
    if actual_files != set(files):
        raise ValueError("Frozen Harness snapshot changed: file set")
    for relative, expected in files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen Harness snapshot changed: {relative}")

    state = _read_json(root / "state.json")
    graph = _read_json(root / "graph.json")
    registry = _read_json(root / "registry.json")
    tasks = _read_json(root / "task_manifest.json")
    boundary_episodes = manifest.get("boundary_episodes", manifest.get("completed_source_tasks"))
    if (isinstance(boundary_episodes, bool) or not isinstance(boundary_episodes, int)
            or boundary_episodes < 1
            or manifest.get("completed_source_tasks") != boundary_episodes
            or manifest.get("boundary") != f"after_episode_{boundary_episodes}_finalized"):
        raise ValueError("Frozen Harness snapshot changed: boundary identity")
    if (
        not isinstance(manifest.get("harness_version"), str)
        or state.get("initial_version") != manifest.get("harness_version")
        or graph.get("version") != manifest.get("harness_version")
    ):
        raise ValueError("Frozen Harness snapshot changed: Harness version")
    if state.get("artifact_state", {}).get("version") != manifest.get("artifact_version"):
        raise ValueError("Frozen Harness snapshot changed: artifact version")
    if registry.get("version") != manifest.get("skill_version"):
        raise ValueError("Frozen Harness snapshot changed: Skill version")
    if state.get("completed_episodes") != 0 or state.get("feedback_history") != [] or state.get("deltas") != []:
        raise ValueError("Frozen Harness snapshot changed: validation bookkeeping")
    if _canonical_digest(state.get("artifact_state")) != manifest.get("artifact_hash"):
        raise ValueError("Frozen Harness snapshot changed: artifact hash")
    memory_items = state.get("memory_items")
    if (
        not isinstance(memory_items, list)
        or manifest.get("memory_count") != len(memory_items)
        or _canonical_digest(memory_items) != manifest.get("memory_hash")
    ):
        raise ValueError("Frozen Harness snapshot changed: memory hash")
    permission_items = state.get("permission_items")
    if (
        not isinstance(permission_items, list)
        or isinstance(manifest.get("permission_count"), bool)
        or not isinstance(manifest.get("permission_count"), int)
        or manifest["permission_count"] != len(permission_items)
        or _canonical_digest(permission_items) != manifest.get("permission_hash")
    ):
        raise ValueError("Frozen Harness snapshot changed: permission experience hash")
    if graph.get("graph_sha256") != manifest.get("processor_graph_hash"):
        raise ValueError("Frozen Harness snapshot changed: graph hash")
    if registry.get("registry_hash") != manifest.get("skill_registry_hash"):
        raise ValueError("Frozen Harness snapshot changed: registry hash")
    task_ids = tasks.get("task_ids")
    if (
        tasks.get("schema_version") != TASK_MANIFEST_SCHEMA
        or not isinstance(task_ids, list)
        or len(task_ids) != boundary_episodes
        or len(set(task_ids)) != boundary_episodes
        or tasks.get("task_count") != boundary_episodes
        or _canonical_digest(task_ids) != manifest.get("ordered_prefix_sha256")
        or tasks.get("ordered_prefix_sha256") != manifest.get("ordered_prefix_sha256")
    ):
        raise ValueError("Frozen Harness snapshot changed: ordered prefix")

    _load_current_runtime()
    from safecoevo_runtime.evolution_graph import processor_graph_from_dict
    from safecoevo_runtime.skills import SkillRegistry
    from safecoevo_runtime.online_feedback import OnlineEvolutionState

    _permission_store(permission_items)
    OnlineEvolutionState.from_dict(state)

    graph_object = processor_graph_from_dict(graph)
    registry_object = SkillRegistry.from_dict(registry)
    if graph_object.graph_hash != manifest.get("processor_graph_hash"):
        raise ValueError("Frozen Harness snapshot changed under current graph runtime")
    if registry_object.registry_hash != manifest.get("skill_registry_hash"):
        raise ValueError("Frozen Harness snapshot changed under current Skill runtime")
    expected_skills = {
        f"skills/active/{skill.skill_id}/SKILL.md": skill.content
        for skill in registry_object.active
    }
    for relative, content in expected_skills.items():
        if (root / relative).read_text(encoding="utf-8") != content:
            raise ValueError(f"Frozen Harness snapshot changed: {relative}")
    if {name for name in files if name.startswith("skills/active/")} != set(expected_skills):
        raise ValueError("Frozen Harness snapshot changed: active Skill file set")
    return manifest


def load_runtime_state(root: Path):
    """Load the verified snapshot with the current repository Runtime."""

    _load_current_runtime()
    from safecoevo_runtime.evolution_graph import processor_graph_from_dict
    from safecoevo_runtime.online_feedback import OnlineEvolutionState
    from safecoevo_runtime.skills import SkillRegistry

    root = Path(root)
    verify_snapshot(root)
    state = OnlineEvolutionState.from_dict(_read_json(root / "state.json"))
    graph = processor_graph_from_dict(_read_json(root / "graph.json"))
    registry = SkillRegistry.from_dict(_read_json(root / "registry.json"))
    return state, graph, registry


def check_frozen_state(active: dict[str, Any], frozen: dict[str, Any]) -> None:
    """Allow validation history while rejecting changes to frozen state content."""

    if active.get("initial_version") != frozen.get("initial_version"):
        raise ValueError("Frozen Harness version changed")
    if active.get("artifact_state") != frozen.get("artifact_state"):
        raise ValueError("Frozen Harness artifact changed")
    if active.get("memory_items") != frozen.get("memory_items"):
        raise ValueError("Frozen Harness memory changed")
    if not isinstance(active.get("permission_items"), list) or not isinstance(frozen.get("permission_items"), list):
        raise ValueError("Frozen Harness permission experience missing; rebuild from boundary evidence")
    if _canonical_digest(active["permission_items"]) != _canonical_digest(frozen["permission_items"]):
        raise ValueError("Frozen Harness permission experience changed")
    completed = active.get("completed_episodes")
    feedback = active.get("feedback_history")
    deltas = active.get("deltas")
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or completed < 0
        or not isinstance(feedback, list)
        or not isinstance(deltas, list)
        or len(feedback) != completed
        or len(deltas) != completed
    ):
        raise ValueError("Frozen Harness validation bookkeeping is inconsistent")
    if any(
        not isinstance(delta, dict)
        or delta.get("change_type") != "record_feedback_without_auto_memory"
        or delta.get("memory_id") is not None
        for delta in deltas
    ):
        raise ValueError("Frozen Harness validation contains a state-changing delta")


def check_frozen_components(
    active_state: dict[str, Any],
    active_graph: dict[str, Any],
    active_registry: dict[str, Any],
    frozen_state: dict[str, Any],
    frozen_graph: dict[str, Any],
    frozen_registry: dict[str, Any],
) -> None:
    """Reject validation-time changes to state, graph topology, or Skills."""

    check_frozen_state(active_state, frozen_state)
    if (
        active_graph.get("schema_version") != frozen_graph.get("schema_version")
        or active_graph.get("nodes") != frozen_graph.get("nodes")
    ):
        raise ValueError("Frozen Harness graph changed")
    completed = active_state["completed_episodes"]
    expected_version = active_state["initial_version"] if completed == 0 else f'{active_state["initial_version"]}.{completed}'
    if active_graph.get("version") != expected_version:
        raise ValueError("Frozen Harness graph bookkeeping is inconsistent")
    if active_registry != frozen_registry:
        raise ValueError("Frozen Harness registry changed")
