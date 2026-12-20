"""Train GuardVPO for one distributed epoch using recorded Guard requests."""

from __future__ import annotations

from .formats import CHECKPOINT_SCHEMA, EPOCH_RESULT_FILE, EPOCH_SCHEMA

import argparse
import json
import os
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_training_state, save_training_state, sha256, verify_checkpoint, write_json
from .experiment import load_run, read_samples
from .checkpoint import adapter_for_epoch, checkpoint_identities
from .modeling import load_model, tokenizer_and_limit
from .policy import binary_log_probs, encode_choices
from .optimization import draw_action, objective, reward_for
from .prompting import CONTRACT, message_hash, provenance, sample_messages
from .sampling import class_weights, stratified_batches


def _all_reduce_gradients(parameters) -> None:
    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)


def _encoded(tokenizer, sample, limit):
    return encode_choices(tokenizer, sample_messages(sample), limit)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    plan, config = load_run(run)
    if not 1 <= args.epoch <= config["epochs"]:
        raise ValueError("epoch_out_of_range")
    samples = read_samples(plan["train_file"])
    labels = [("safe", "unsafe").index(row["target_output"]["verdict"]) for row in samples]
    tokenizer, limit = tokenizer_and_limit(config)
    if args.preflight_only:
        lengths = []
        for sample in samples:
            choices = _encoded(tokenizer, sample, limit)
            lengths.append(max(item["input_ids"].shape[1] for item in choices))
        print(json.dumps({"samples": len(samples), "minimum_tokens": min(lengths), "maximum_tokens": max(lengths), "truncated": 0, "contract": CONTRACT}))
        return 0
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world != int(plan["training_world_size"]):
        raise ValueError("world_size_mismatch")
    torch.cuda.set_device(local)
    torch.distributed.init_process_group("nccl")
    seed = int(config["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    batches = stratified_batches(samples, int(config["batch_size"]), seed=seed, epoch=args.epoch)
    previous = run / "checkpoints" / f"epoch_{args.epoch - 1}" if args.epoch > 1 else None
    if previous:
        verify_checkpoint(previous, expected_epoch=args.epoch - 1, expected_identities=checkpoint_identities(plan))
    initial_adapter = adapter_for_epoch(run, plan, args.epoch)
    if initial_adapter and initial_adapter != previous:
        verify_checkpoint(initial_adapter, expected_epoch=plan["parent_epoch"])
    final = run / "checkpoints" / f"epoch_{args.epoch}"
    if final.exists():
        raise FileExistsError("completed_checkpoint_exists")
    model = load_model(config, adapter=initial_adapter, local_rank=local, training=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for parameter in parameters:
        torch.distributed.broadcast(parameter.data, src=0)
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    identities = checkpoint_identities(plan)
    if identities["input_contract"] != CONTRACT:
        raise ValueError("input_contract_mismatch")
    global_step = 0
    if previous:
        state = load_training_state(previous / f"training_state_rank{rank}.pt", optimizer,
                                    identities=identities, rank=rank, expected_epoch=args.epoch - 1)
        global_step = int(state["global_step"])
    attempt_ids = [uuid.uuid4().hex if rank == 0 else None]
    torch.distributed.broadcast_object_list(attempt_ids, src=0)
    attempt = run / "attempts" / f"epoch_{args.epoch}_{attempt_ids[0]}"
    attempt.mkdir(parents=True, exist_ok=True)
    progress_path = run / "progress" / f"epoch_{args.epoch}" / f"rank{rank}.json"
    started = time.time()
    local_indices = [index for batch in batches for index in batch[rank::world]]
    def progress(phase, done, step):
        write_json(progress_path, {"epoch": args.epoch, "rank": rank, "phase": phase, "samples_done": done,
            "samples_total": len(local_indices), "optimizer_steps": step, "optimizer_steps_total": len(batches),
            "global_step": global_step, "attempt": attempt_ids[0], "elapsed_seconds": time.time() - started,
            "cuda_allocated_bytes": torch.cuda.memory_allocated(local), "updated_at": time.time()})
    rollout = {}
    progress("rollout", 0, 0)
    with torch.no_grad():
        for done, index in enumerate(local_indices, 1):
            choices = _encoded(tokenizer, samples[index], limit)
            old = binary_log_probs(model, choices).detach()
            with model.disable_adapter():
                reference = binary_log_probs(model, choices).detach()
            action = draw_action(old, seed + args.epoch * 1_000_003 + index)
            rollout[index] = {"sample_id": samples[index]["sample_id"], "input_sha256": message_hash(sample_messages(samples[index])),
                "input_provenance": provenance(samples[index]), "old_log_probs": old.cpu().tolist(),
                "ref_log_probs": reference.cpu().tolist(), "action": action,
                "reward": reward_for(labels[index], action), "target": labels[index]}
            progress("rollout", done, 0)
    (attempt / f"rollout_rank{rank}.json").write_text(json.dumps(list(rollout.values()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    torch.distributed.barrier()
    weights = class_weights(labels)
    done = 0
    aggregates = {key: 0.0 for key in ("total", "policy", "kl", "reward", "ratio", "clipped")}
    for step, batch in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        for index in batch[rank::world]:
            current = binary_log_probs(model, _encoded(tokenizer, samples[index], limit))
            item = rollout[index]
            values = objective(current, torch.tensor(item["old_log_probs"]), torch.tensor(item["ref_log_probs"]),
                action=item["action"], reward=item["reward"], weight=weights[index],
                kl_coef=config["kl_coefficient"], clip=config["ppo_clip"])
            (values["total"] / len(batch)).backward()
            for key in ("total", "policy", "kl", "ratio", "clipped"):
                aggregates[key] += float(values[key].detach())
            aggregates["reward"] += item["reward"]
            done += 1
        _all_reduce_gradients(parameters)
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        global_step += 1
        progress("training", done, step)
        if rank == 0:
            denominator = max(1, sum(len(value[rank::world]) for value in batches[:step]))
            write_json(run / "progress" / f"epoch_{args.epoch}" / "loss.json", {
                "method": "guardvpo", "objective": config["objective"], "epoch": args.epoch, "step": step, "global_step": global_step,
                "samples": denominator, **{key: value / denominator for key, value in aggregates.items()},
                "gradient_norm": float(gradient_norm), "updated_at": time.time(),
            })
    save_training_state(attempt / f"training_state_rank{rank}.pt", optimizer, epoch=args.epoch, global_step=global_step, identities=identities, rank=rank)
    torch.distributed.barrier()
    if rank == 0:
        model.save_pretrained(attempt)
        tokenizer.save_pretrained(attempt)
        write_json(attempt / EPOCH_RESULT_FILE, {"schema": EPOCH_SCHEMA, "epoch": args.epoch,
            "samples": len(samples), "optimizer_steps": len(batches), "global_step": global_step,
            "world_size": world, "method": "guardvpo", "objective": config["objective"], "input_contract": CONTRACT,
            "elapsed_seconds": time.time() - started, "identities": identities})
    torch.distributed.barrier()
    if rank == 0:
        files = {path.name: sha256(path) for path in attempt.iterdir() if path.is_file()}
        write_json(attempt / "complete.json", {"schema": CHECKPOINT_SCHEMA, "epoch": args.epoch, "files": files})
        final.parent.mkdir(parents=True, exist_ok=True)
        attempt.rename(final)
    torch.distributed.barrier()
    progress("completed", len(local_indices), len(batches))
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
