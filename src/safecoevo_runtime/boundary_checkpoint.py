"""Atomically commit the Harness state after all post-task processing finishes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

from .online_feedback import OnlineEvolutionState
from .evolution_graph import processor_graph_from_dict
from .skills import SkillRegistry


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_record(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    record = {"payload": payload, "sha256": digest(payload)}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".boundary-", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(record, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, path)
        if os.name != "nt":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def read_record(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not isinstance(record.get("payload"), dict):
        raise ValueError("Invalid Harness boundary record")
    if record.get("sha256") != digest(record["payload"]):
        raise ValueError("Harness boundary record integrity mismatch")
    return record["payload"]


def boundary_path(root, ordinal):
    return Path(root) / "harness_snapshots" / f"{ordinal:06d}.json"


def validate_boundary(payload, rows):
    ordinal = payload.get("ordinal")
    ids = [row.get("task_id") for row in rows]
    if (payload.get("schema") != "safecoevo_task_boundary" or payload.get("phase") != "finalized"
            or type(ordinal) is not int or ordinal < 1 or ordinal != len(rows)
            or any(not isinstance(task, str) or not task for task in ids)
            or len(set(ids)) != len(ids) or payload.get("task_ids") != ids
            or payload.get("rows_sha256") != digest(rows)):
        raise ValueError("Harness boundary does not match the completed task prefix")
    raw_state = payload.get("state")
    if not isinstance(raw_state, dict) or "permission_items" not in raw_state:
        raise ValueError("Harness boundary lacks explicit permission experience")
    state = OnlineEvolutionState.from_dict(raw_state)
    graph = processor_graph_from_dict(payload["graph"])
    SkillRegistry.from_dict(payload["registry"])
    feedback_rows = [row for row in rows if isinstance(row.get("official_feedback"), dict)]
    if (state.completed_episodes != len(feedback_rows) or graph.version != state.version
            or [item.task_id for item in state.feedback_history] != [row["task_id"] for row in feedback_rows]):
        raise ValueError("Harness boundary state lineage differs from its task prefix")


def write_boundary(root, *, rows, state, graph, registry, consolidation):
    payload = dict(schema="safecoevo_task_boundary", phase="finalized", ordinal=len(rows),
                   task_ids=[row["task_id"] for row in rows], rows_sha256=digest(rows),
                   state=state.to_dict(), graph=graph.to_dict(), registry=registry.to_dict(),
                   consolidation=consolidation)
    validate_boundary(payload, rows)
    atomic_record(boundary_path(root, len(rows)), payload)
    return payload


def finalize_boundary(root, *, rows, state, graph, registry, due, consolidate,
                      publish, checkpoint, allow_retry=False):
    """Persist a prepared consolidation before publishing it; resume before the next task."""
    if not rows:
        return registry
    path = boundary_path(root, len(rows))
    if path.exists():
        existing = read_record(path)
        if existing.get("rows_sha256") == digest(rows):
            validate_boundary(existing, rows)
            if (digest(existing["state"]) != digest(state.to_dict())
                    or digest(existing["graph"]) != digest(graph.to_dict())
                    or digest(existing["registry"]) != digest(registry.to_dict())):
                raise ValueError("Active Harness differs from its finalized boundary")
            return registry
        if not allow_retry:
            raise ValueError("Finalized task prefix changed without an explicit retry")
    pending_path = path.with_suffix(".pending.json")
    identity = digest(dict(rows=rows, state=state.to_dict(), graph=graph.to_dict()))
    if pending_path.exists():
        pending = read_record(pending_path)
        if pending.get("identity") != identity:
            if not allow_retry:
                raise ValueError("Pending Harness boundary input changed")
            pending = None
    else:
        pending = None
    if pending is None:
        pending = dict(identity=identity, phase="pending", due=bool(due),
                       parent=registry.to_dict())
        atomic_record(pending_path, pending)
    if pending["phase"] == "pending":
        if not pending["due"] and digest(registry.to_dict()) != digest(pending["parent"]):
            raise ValueError("Pending consolidation parent changed")
        result = consolidate(registry) if pending["due"] else {"status": "not_due"}
        target = result.get("registry") or registry
        pending.update(phase="prepared", result={k: v for k, v in result.items() if k != "registry"},
                       target=target.to_dict())
        atomic_record(pending_path, pending)
    if pending["phase"] != "prepared":
        raise ValueError("Unknown pending Harness boundary phase")
    target = SkillRegistry.from_dict(pending["target"])
    if digest(registry.to_dict()) not in {digest(pending["parent"]), digest(pending["target"])}:
        raise ValueError("Consolidation checkpoint is neither parent nor successor")
    publish(target)
    checkpoint(target)
    write_boundary(root, rows=rows, state=state, graph=graph, registry=target,
                   consolidation=pending["result"])
    pending_path.unlink(missing_ok=True)
    return target
