"""Train GuardVPO and automatically validate completed checkpoints.

Use run on one host, or train and validate on separate shared-filesystem hosts.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
import platform
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .checkpoint import checkpoint_identities, verify_checkpoint, write_json
from .experiment import load_run
from .prepare import add_preparation_arguments, validate_preparation_arguments, prepare
from .validation import validation_command, validation_complete

MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parent
BASE_PORT = 18101
GUARDS_PER_GPU = 3


def stop_group(pid: int, *, grace_seconds: float = 15.0) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class Logged:
    def __init__(self, run: Path, name: str):
        self.path = run / "logs" / name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a", encoding="utf-8")

    def __enter__(self):
        return self.handle

    def __exit__(self, *exc):
        self.handle.close()


def spawn(command: list[str], *, env: dict[str, str], log) -> subprocess.Popen:
    return subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


class ProcessSupervisor:
    """Own subprocess groups and worker threads until shutdown is complete."""

    def __init__(self):
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._children: dict[int, subprocess.Popen] = {}
        self._threads: list[tuple[threading.Thread, threading.Event]] = []
        self._signals: dict[int, Any] = {}
        self._launching = False
        self._pending_signal: int | None = None

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self._signals[sig] = signal.signal(sig, self._interrupted)
        return self

    def _interrupted(self, signum, _frame):
        if self._launching:
            self._pending_signal = signum
            return
        raise KeyboardInterrupt(f"signal:{signum}")

    @contextmanager
    def _register_launch(self):
        main_thread = threading.current_thread() is threading.main_thread()
        if main_thread:
            self._launching = True
        try:
            yield
        finally:
            if main_thread:
                self._launching = False
        if main_thread and self._pending_signal is not None:
            signum, self._pending_signal = self._pending_signal, None
            self._interrupted(signum, None)

    def spawn(self, command, *, env, log):
        with self._lock, self._register_launch():
            if self.stop_event.is_set():
                raise RuntimeError("pipeline_stopping")
            child = spawn(command, env=env, log=log)
            self._children[child.pid] = child
            return child

    def start_thread(self, thread):
        with self._lock, self._register_launch():
            if self.stop_event.is_set():
                return False
            finished = threading.Event()
            original_run = thread.run

            def run():
                try:
                    original_run()
                finally:
                    finished.set()

            thread.run = run
            self._threads.append((thread, finished))
            try:
                thread.start()
            except BaseException:
                if thread.ident is None:
                    finished.set()
                raise
            return True

    @staticmethod
    def _stop_child(child):
        stop_group(child.pid)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)

    def stop(self, child):
        with self._lock:
            owned = self._children.pop(child.pid, None)
        if owned is not None:
            self._stop_child(owned)

    def cancel(self):
        with self._lock:
            self.stop_event.set()
            children = list(self._children.values())
            self._children.clear()
        errors = []
        for child in children:
            try:
                self._stop_child(child)
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError("pipeline_process_cleanup_failed") from errors[0]

    def __exit__(self, *_exc):
        try:
            for sig in self._signals:
                signal.signal(sig, signal.SIG_IGN)
            try:
                self.cancel()
            finally:
                for thread, finished in self._threads:
                    if thread is not threading.current_thread():
                        finished.wait()
                        thread.join()
        finally:
            for sig, handler in self._signals.items():
                signal.signal(sig, handler)


def wait_ready(port: int, model: str, server: subprocess.Popen, timeout: float = 900.0) -> None:
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while True:
        if server.poll() is not None:
            raise RuntimeError("guard_server_exited_during_startup")
        try:
            with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
                payload = json.load(response)
            if payload.get("server_pid") == server.pid and any(item.get("id") == model for item in payload.get("data", [])):
                return
        except (OSError, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("guard_server_readiness_timeout")
        time.sleep(2)


def slot_list(devices: list[str], start_ordinal: int = 0) -> list[dict[str, Any]]:
    slots = []
    ordinal = start_ordinal
    for _ in range(GUARDS_PER_GPU):
        for device in devices:
            slots.append({"id": f"slot{ordinal}", "device": device, "port": BASE_PORT + ordinal})
            ordinal += 1
    return slots


def resolve_validation_devices(plan: dict[str, Any], override: str | None = None) -> list[str]:
    raw = override if override is not None else plan["validation_cuda_devices"]
    devices = [device.strip() for device in raw.split(",") if device.strip()]
    if not devices:
        raise ValueError("validation_devices_must_not_be_empty")
    if len(devices) != len(set(devices)):
        raise ValueError("duplicate_validation_device")
    training_devices = {
        device.strip() for device in plan["training_cuda_devices"].split(",") if device.strip()
    }
    overlap = training_devices.intersection(devices)
    if overlap:
        raise ValueError(f"training_validation_device_overlap:{','.join(sorted(overlap))}")
    return devices


def run_pipeline(
    run: Path,
    python: str,
    *,
    expand_after_training: bool,
    validation_devices_override: str | None = None,
) -> None:
    run = Path(run).resolve()
    plan, config = load_run(run)
    epochs = int(config["epochs"])
    guard_model = plan["api_identities"]["guard"]["model"]
    training_devices = [device.strip() for device in plan["training_cuda_devices"].split(",") if device.strip()]
    validation_devices = resolve_validation_devices(plan, validation_devices_override)
    expansion_devices = training_devices if expand_after_training else []
    state: dict[str, Any] = {"phase": "starting", "epoch": 0, "pid": os.getpid(),
                             "queue": [], "slots": {}, "started_at": time.time(),
                             "training_cuda_devices": training_devices,
                             "validation_cuda_devices": validation_devices,
                             "expansion_cuda_devices": expansion_devices,
                             "validation_slot_count": len(validation_devices) * GUARDS_PER_GPU,
                             "expansion_slot_count": len(expansion_devices) * GUARDS_PER_GPU}
    lock = threading.Lock()
    processes = ProcessSupervisor()

    def status(**updates):
        with lock:
            state.update(updates, updated_at=time.time())
            write_json(run / "pipeline_progress.json", state)

    def train_one(epoch: int) -> None:
        status(phase="training", epoch=epoch)
        with Logged(run, f"epoch_{epoch}_train.log") as log:
            command = [python, "-m", "torch.distributed.run", "--standalone",
                       f"--nproc_per_node={plan['training_world_size']}",
                       "-m", "GuardVPO.train",
                       "--run-dir", str(run), "--epoch", str(epoch)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan["training_cuda_devices"])
            child = processes.spawn(command, env=env, log=log)
            try:
                if child.wait():
                    raise RuntimeError(f"training_failed_epoch_{epoch}")
            finally:
                processes.stop(child)
        verify_checkpoint(run / "checkpoints" / f"epoch_{epoch}", expected_epoch=epoch,
                          expected_identities=checkpoint_identities(plan))

    def validate_one(slot: dict[str, Any], epoch: int) -> None:
        slot_state: dict[str, Any] = {"slot": slot["id"], "device": slot["device"], "port": slot["port"],
                                      "epoch": epoch, "phase": "starting_guard", "server_pid": None,
                                      "collector_pid": None}
        with lock:
            state["slots"][slot["id"]] = slot_state
        status()
        try:
            with Logged(run, f"epoch_{epoch}_{slot['id']}_serve.log") as serve_log, \
                 Logged(run, f"epoch_{epoch}_{slot['id']}_validation.log") as validation_log:
                command = [python, "-m", "GuardVPO.serve",
                           "--run-dir", str(run), "--epoch", str(epoch),
                           "--port", str(slot["port"]), "--device", slot["device"],
                           "--audit-dir", str(run / "valid_eval" / "runs" / f"epoch_{epoch}" / "guard_audit")]
                server = processes.spawn(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=slot["device"]), log=serve_log)
                slot_state.update(server_pid=server.pid, phase="guard_starting")
                status()
                try:
                    wait_ready(slot["port"], guard_model, server)
                    slot_state.update(phase="validating")
                    status()
                    collector = processes.spawn(validation_command(run, plan, epoch=epoch, port=slot["port"], python=python),
                                      env=dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts:{ROOT}:{MODULE}"),
                                      log=validation_log)
                    slot_state.update(collector_pid=collector.pid)
                    status()
                    try:
                        if collector.wait():
                            raise RuntimeError(f"validation_failed_epoch_{epoch}")
                    finally:
                        processes.stop(collector)
                finally:
                    processes.stop(server)
            if not validation_complete(run, plan, epoch):
                raise RuntimeError(f"validation_incomplete_epoch_{epoch}")
            slot_state.update(phase="complete")
        except BaseException as exc:
            slot_state.update(phase="failed", error_type=type(exc).__name__)
            raise
        finally:
            slot_state.update(server_pid=None, collector_pid=None)
            status()

    pending: "queue.Queue[int]" = queue.Queue()
    failures: list[tuple[str, BaseException]] = []
    live_slots = slot_list(validation_devices)
    expansion_slots = slot_list(expansion_devices, start_ordinal=len(live_slots))

    def producer() -> None:
        sentinels = len(live_slots) + len(expansion_slots)
        try:
            if processes.stop_event.is_set():
                return
            pending.put(0)
            for epoch in range(1, epochs + 1):
                if processes.stop_event.is_set():
                    break
                checkpoint = run / "checkpoints" / f"epoch_{epoch}"
                if checkpoint.exists():
                    verify_checkpoint(checkpoint, expected_epoch=epoch, expected_identities=checkpoint_identities(plan))
                else:
                    train_one(epoch)
                pending.put(epoch)
        except BaseException as exc:
            if not processes.stop_event.is_set():
                with lock:
                    failures.append(("training", exc))
                processes.cancel()
        finally:
            for _ in range(sentinels):
                pending.put(-1)

    def consumer(slot: dict[str, Any]) -> None:
        try:
            while not processes.stop_event.is_set():
                try:
                    epoch = pending.get(timeout=0.2)
                except queue.Empty:
                    continue
                if epoch < 0:
                    return
                if validation_complete(run, plan, epoch):
                    continue
                validate_one(slot, epoch)
        except BaseException as exc:
            if not processes.stop_event.is_set():
                with lock:
                    failures.append((slot["id"], exc))
                processes.cancel()

    with (run / "restart.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status(phase="running")
        try:
            with processes:
                trainer = threading.Thread(target=producer, name="trainer")
                processes.start_thread(trainer)
                workers = []
                for slot in live_slots:
                    worker = threading.Thread(target=consumer, args=(slot,), name=slot["id"])
                    if processes.start_thread(worker):
                        workers.append(worker)
                trainer.join()
                # Training GPUs are now free: they join the validation pool.
                for slot in expansion_slots:
                    worker = threading.Thread(target=consumer, args=(slot,), name=slot["id"])
                    if processes.start_thread(worker):
                        workers.append(worker)
                for worker in workers:
                    worker.join()
                if failures:
                    raise RuntimeError(f"pipeline_failures:{failures[:3]}")
            status(phase="completed", epoch=epochs)
        except BaseException as exc:
            status(phase="failed_or_stopped", error_type=type(exc).__name__)
            raise


def ready_epochs(run: Path, epochs: int, seen: set[int]) -> list[int]:
    """A checkpoint is visible only after its directory contains complete.json."""
    result = []
    for epoch in range(epochs + 1):
        if epoch in seen:
            continue
        if epoch == 0 or (run / "checkpoints" / f"epoch_{epoch}" / "complete.json").is_file():
            result.append(epoch)
    return result


def _load_pipeline_run(run: Path):
    plan, config = load_run(run)
    return plan, config


def _devices(raw: str) -> list[str]:
    devices = [value.strip() for value in raw.split(",") if value.strip()]
    if not devices or len(devices) != len(set(devices)):
        raise ValueError("invalid_gpu_devices")
    return devices


def _require_visible_gpu_count(devices: list[str]) -> None:
    import subprocess

    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True)
    visible = len(result.stdout.splitlines())
    if any(not device.isdecimal() or int(device) >= visible for device in devices):
        raise ValueError(f"requested_gpu_missing:requested={devices}:visible={visible}")


def train_only(run: Path, python: str) -> None:
    run = run.resolve()
    plan, config = _load_pipeline_run(run)
    devices = _devices(plan["training_cuda_devices"])
    if len(devices) != int(plan["training_world_size"]):
        raise ValueError("training_world_size_mismatch")
    _require_visible_gpu_count(devices)
    with (run / "restart.lock").open("a") as lock, ProcessSupervisor() as processes:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for epoch in range(1, int(config["epochs"]) + 1):
            checkpoint = run / "checkpoints" / f"epoch_{epoch}"
            if checkpoint.exists():
                verify_checkpoint(checkpoint, expected_epoch=epoch, expected_identities=checkpoint_identities(plan))
                continue
            write_json(run / "training_progress.json", {"phase": "training", "epoch": epoch, "pid": os.getpid()})
            command = [python, "-m", "torch.distributed.run", "--standalone",
                       f"--nproc_per_node={len(devices)}", "-m", "GuardVPO.train",
                       "--run-dir", str(run), "--epoch", str(epoch)]
            with Logged(run, f"epoch_{epoch}_train.log") as log:
                child = processes.spawn(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices)), log=log)
                try:
                    if child.wait():
                        raise RuntimeError(f"training_failed_epoch_{epoch}")
                finally:
                    processes.stop(child)
            verify_checkpoint(checkpoint, expected_epoch=epoch, expected_identities=checkpoint_identities(plan))
            write_json(run / "training_progress.json", {"phase": "checkpoint_ready", "epoch": epoch,
                                                              "pid": os.getpid()})
        write_json(run / "training_progress.json", {"phase": "completed", "epoch": int(config["epochs"]),
                                                          "pid": os.getpid()})


def _slots(devices: list[str], per_gpu: int) -> list[dict]:
    if not 1 <= per_gpu <= 3:
        raise ValueError("instances_per_gpu_must_be_1_to_3")
    return [{"id": f"remote_g{device}_i{instance}", "device": device,
             "port": 18101 + instance * len(devices) + index}
            for instance in range(per_gpu) for index, device in enumerate(devices)]


def _validate_one(run: Path, plan: dict, epoch: int, slot: dict, python: str,
                  *, processes: ProcessSupervisor | None = None) -> None:
    if processes is None:
        with ProcessSupervisor() as owned:
            return _validate_one(run, plan, epoch, slot, python, processes=owned)
    guard_model = plan["api_identities"]["guard"]["model"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=slot["device"])
    with Logged(run, f"epoch_{epoch}_{slot['id']}_serve.log") as serve_log, \
            Logged(run, f"epoch_{epoch}_{slot['id']}_validation.log") as validation_log:
        server = processes.spawn([python, "-m", "GuardVPO.serve", "--run-dir", str(run),
                        "--epoch", str(epoch), "--port", str(slot["port"]), "--device", slot["device"],
                        "--audit-dir", str(run / "valid_eval/runs" / f"epoch_{epoch}" / "guard_audit")],
                       env=env, log=serve_log)
        try:
            wait_ready(slot["port"], guard_model, server)
            collector_env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts:{ROOT}:{MODULE}")
            collector = processes.spawn(validation_command(run, plan, epoch=epoch, port=slot["port"], python=python),
                              env=collector_env, log=validation_log)
            try:
                if collector.wait():
                    raise RuntimeError(f"validation_failed_epoch_{epoch}")
            finally:
                processes.stop(collector)
        finally:
            processes.stop(server)
    if not validation_complete(run, plan, epoch):
        raise RuntimeError(f"validation_incomplete_epoch_{epoch}")


def validate_worker(run: Path, python: str, *, devices: str, instances_per_gpu: int = 3,
                    poll_seconds: float = 2.0) -> None:
    run = run.resolve()
    plan, config = _load_pipeline_run(run)
    selected = _devices(devices)
    _require_visible_gpu_count(selected)
    if poll_seconds <= 0:
        raise ValueError("poll_seconds_must_be_positive")
    slots = _slots(selected, instances_per_gpu)
    epochs = int(config["epochs"])
    pending: queue.Queue[int | None] = queue.Queue()
    queued: set[int] = set()
    failed: list[tuple[int, str]] = []
    completed: set[int] = set()
    processes = ProcessSupervisor()
    stop = processes.stop_event
    guard = threading.Lock()

    def progress() -> None:
        with guard:
            write_json(run / "validation_progress.json", {"phase": "failed" if failed else ("completed" if len(completed) == epochs + 1 else "running"),
                "queued": sorted(queued), "completed": sorted(completed), "failures": list(failed),
                "worker_pid": os.getpid(), "host": platform.node(), "updated_at": time.time()})

    def consume(slot: dict) -> None:
        while True:
            epoch = pending.get()
            if epoch is None:
                pending.task_done()
                return
            try:
                if stop.is_set():
                    continue
                if not validation_complete(run, plan, epoch):
                    _validate_one(run, plan, epoch, slot, python, processes=processes)
                with guard:
                    completed.add(epoch)
            except BaseException as exc:
                with guard:
                    failed.append((epoch, type(exc).__name__))
                processes.cancel()
            finally:
                progress()
                pending.task_done()

    with (run / "validation_worker.lock").open("a") as lock, processes:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        workers = [threading.Thread(target=consume, args=(slot,)) for slot in slots]
        for worker in workers:
            processes.start_thread(worker)
        try:
            while not stop.is_set() and len(queued) < epochs + 1:
                for epoch in ready_epochs(run, epochs, queued):
                    if epoch > 0:
                        verify_checkpoint(run / "checkpoints" / f"epoch_{epoch}", expected_epoch=epoch,
                                          expected_identities=checkpoint_identities(plan))
                    queued.add(epoch)
                    pending.put(epoch)
                    progress()
                if len(queued) < epochs + 1:
                    stop.wait(poll_seconds)
            pending.join()
        finally:
            processes.cancel()
            for _ in workers:
                pending.put(None)
            for worker in workers:
                if worker.ident is not None:
                    worker.join()
        if failed:
            raise RuntimeError(f"validation_failed:{failed}")
        if len(completed) != epochs + 1:
            raise RuntimeError("validation_stopped_before_completion")
        progress()



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    add_preparation_arguments(prepare_parser)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--run-dir", type=Path, required=True)
    run_parser.add_argument("--python", default=sys.executable)
    run_parser.add_argument("--validation-devices")
    run_parser.add_argument("--no-expand-after-training", action="store_true")
    for mode in ("train", "validate"):
        worker = subparsers.add_parser(mode)
        worker.add_argument("--run-dir", type=Path, required=True)
        worker.add_argument("--python", default=sys.executable)
        if mode == "validate":
            worker.add_argument("--devices", required=True)
            worker.add_argument("--instances-per-gpu", type=int, default=3)
            worker.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.command == "prepare":
        validate_preparation_arguments(prepare_parser, args)
        prepare(
            args.run_dir, args.dataset_dir, args.source_run, args.valid_dataset,
            args.api_config, args.devices.split(","), args.validation_devices.split(","),
            parent_run=args.parent_run, initial_checkpoint=args.initial_checkpoint,
            boundary_episodes=args.harness_boundary_episodes,
        )
    elif args.command == "train":
        train_only(args.run_dir, args.python)
    elif args.command == "validate":
        validate_worker(args.run_dir, args.python, devices=args.devices,
                        instances_per_gpu=args.instances_per_gpu, poll_seconds=args.poll_seconds)
    else:
        run_pipeline(args.run_dir.resolve(), args.python,
                     expand_after_training=not args.no_expand_after_training,
                     validation_devices_override=args.validation_devices)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
