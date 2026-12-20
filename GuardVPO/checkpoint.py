"""Hash-verified adapter, optimizer and RNG checkpoints."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .formats import CHECKPOINT_SCHEMA, EPOCH_RESULT_FILE, EPOCH_SCHEMA, OPTIMIZER_SCHEMA

if TYPE_CHECKING:
    import torch


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_training_state(path: Path, optimizer: torch.optim.Optimizer, *, epoch: int, global_step: int, identities: Mapping[str, Any], rank: int) -> None:
    import torch

    torch.save({
        "schema": OPTIMIZER_SCHEMA,
        "epoch": epoch,
        "global_step": global_step,
        "identities": dict(identities),
        "rank": rank,
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }, path)


def load_training_state(path: Path, optimizer: torch.optim.Optimizer, *, identities: Mapping[str, Any], rank: int,
                        expected_epoch: int | None = None) -> dict[str, Any]:
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    if value.get("schema") != OPTIMIZER_SCHEMA or value.get("identities") != dict(identities) or value.get("rank") != rank:
        raise ValueError("checkpoint_identity_mismatch")
    if expected_epoch is not None and value.get("epoch") != expected_epoch:
        raise ValueError("checkpoint_optimizer_epoch_mismatch")
    optimizer.load_state_dict(value["optimizer"])
    random.setstate(value["python_rng"])
    np.random.set_state(value["numpy_rng"])
    torch.set_rng_state(value["torch_rng"])
    torch.cuda.set_rng_state(value["cuda_rng"])
    return value


def checkpoint_identities(plan: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "config": plan["training_config_sha256"], "data": plan["train_file_sha256"],
        "input_contract": plan["input_contract"], "world_size": plan["training_world_size"],
    }


def verify_checkpoint(path: str | Path, *, expected_epoch: int | None = None,
                      expected_identities: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path).resolve()
    manifest = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("invalid_checkpoint_schema")
    epoch = manifest.get("epoch")
    directory_epoch = re.fullmatch(r"epoch_([0-9]+)", path.name)
    if (isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1
            or (expected_epoch is not None and epoch != expected_epoch)
            or (directory_epoch is not None and int(directory_epoch.group(1)) != epoch)):
        raise ValueError("checkpoint_epoch_mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("checkpoint_file_manifest_missing")
    actual = {file.relative_to(path).as_posix() for file in path.rglob("*")
              if file.is_file() and file != path / "complete.json"}
    if actual != set(files):
        raise ValueError("checkpoint_file_set_mismatch")
    required = {"adapter_config.json", EPOCH_RESULT_FILE, "tokenizer_config.json"}
    weights = {"adapter_model.safetensors", "adapter_model.bin"}.intersection(files)
    if not required.issubset(files) or len(weights) != 1:
        raise ValueError("checkpoint_required_files_missing")
    for name, digest in files.items():
        if not isinstance(name, str) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("checkpoint_file_manifest_invalid")
        candidate = (path / name).resolve()
        if (not candidate.is_relative_to(path) or not candidate.is_file()
                or candidate.stat().st_size == 0 or sha256(candidate) != digest):
            raise ValueError(f"checkpoint_file_changed:{name}")
    adapter = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(adapter, dict) or adapter.get("peft_type") != "LORA":
        raise ValueError("checkpoint_adapter_config_invalid")
    epoch_result = json.loads((path / EPOCH_RESULT_FILE).read_text(encoding="utf-8"))
    if (not isinstance(epoch_result, dict) or epoch_result.get("schema") != EPOCH_SCHEMA
            or epoch_result.get("epoch") != epoch):
        raise ValueError("checkpoint_epoch_record_mismatch")
    identities = epoch_result.get("identities")
    world_size = epoch_result.get("world_size")
    if (isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1
            or not isinstance(identities, dict) or identities.get("world_size") != world_size
            or not isinstance(identities.get("input_contract"), str) or not identities["input_contract"]
            or any(not isinstance(identities.get(key), str)
                   or not re.fullmatch(r"[0-9a-f]{64}", identities[key]) for key in ("config", "data"))):
        raise ValueError("checkpoint_training_identity_invalid")
    if expected_identities is not None and identities != dict(expected_identities):
        raise ValueError("checkpoint_training_identity_mismatch")
    expected_states = {f"training_state_rank{rank}.pt" for rank in range(world_size)}
    actual_states = {name for name in files if name.startswith("training_state_rank")}
    if actual_states != expected_states:
        raise ValueError("checkpoint_optimizer_states_missing")
    return manifest


def adapter_for_epoch(run: Path, plan: dict, epoch: int) -> Path | None:
    if epoch < 0:
        raise ValueError("negative_epoch")
    if epoch == 0 and plan.get("parent_checkpoint"):
        return Path(plan["parent_checkpoint"])
    if epoch == 0:
        return None
    if epoch == 1 and plan.get("parent_checkpoint"):
        return Path(plan["parent_checkpoint"])
    if epoch == 1:
        return None
    return run / "checkpoints" / f"epoch_{epoch - 1}"
