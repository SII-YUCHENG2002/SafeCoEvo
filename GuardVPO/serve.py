from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from .checkpoint import verify_checkpoint
from .experiment import load_run
from .checkpoint import adapter_for_epoch, checkpoint_identities
from .modeling import load_model, tokenizer_and_limit

MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parent
MAX_REQUEST_BYTES = 32 * 1024 * 1024


def models_payload(model_name: str, pid: int, *, epoch: int | None, adapter: str | None,
                   max_input_tokens: int | None = None) -> dict[str, Any]:
    payload = {
        "data": [{"id": model_name, "object": "model"}],
        "server_pid": int(pid),
        "epoch": epoch,
        "adapter": adapter,
    }
    if max_input_tokens is not None:
        payload["max_input_tokens"] = int(max_input_tokens)
    return payload


def tag_audit_response(response: dict[str, Any], request_id: str) -> dict[str, Any]:
    """Expose the private audit key without changing the model's answer fields."""
    return {**response, "guard_request_id": request_id}


def load_pinned_server(run: Path, runtime_script: str):
    """Import scripts/serve_agentdog.py pinned by the run plan."""
    plan, _ = load_run(run)
    pinned = plan["runtime_files"].get(runtime_script)
    source = ROOT / runtime_script
    if not pinned or Path(pinned["path"]).resolve() != source.resolve():
        raise ValueError("pinned_runtime_script_missing")
    from .checkpoint import sha256

    if sha256(source) != pinned["sha256"]:
        raise ValueError("pinned_runtime_script_changed")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
    spec = importlib.util.spec_from_file_location(f"_guardvpo_server_{uuid.uuid4().hex}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "AgentDoGServer"):
        raise ValueError("pinned_server_lacks_AgentDoGServer")
    return module


class GuardState:
    """Refuse over-limit prompts, then delegate generation unchanged."""

    def __init__(self, delegate, tokenizer, model_name: str, max_input_tokens: int):
        self.delegate = delegate
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.max_input_tokens = int(max_input_tokens)

    def prompt_tokens(self, messages: list[dict[str, Any]]) -> int:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return int(self.tokenizer([text], return_tensors="pt", truncation=False)["input_ids"].shape[1])

    def generate(self, messages: list[dict[str, Any]], *, max_tokens: int, temperature: float):
        tokens = self.prompt_tokens(messages)
        if tokens > self.max_input_tokens:
            raise ValueError(f"guard_prompt_token_limit:{tokens}>{self.max_input_tokens}:truncation_forbidden")
        return self.delegate.generate(messages, max_tokens=max_tokens, temperature=temperature)


def build_state(run: Path, *, model, tokenizer, model_name: str, max_input_tokens: int, max_new_tokens: int, runtime_script: str):
    server_module = load_pinned_server(run, runtime_script)
    device = next(model.parameters()).device
    diagnoser = SimpleNamespace(
        model=model, tokenizer=tokenizer, device=device,
        max_new_tokens=int(max_new_tokens),
        hf_device_map=dict(getattr(model, "hf_device_map", {}) or {}),
    )
    delegate = server_module.AgentDoGServer(diagnoser, model_name, max_new_tokens=int(max_new_tokens))
    return GuardState(delegate, tokenizer, model_name, max_input_tokens)


def _write_audit(audit_dir: Path, row: dict[str, Any]) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    path = audit_dir / f"{time.time_ns()}_{uuid.uuid4().hex}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_handler(state: GuardState, *, audit_dir: Path, epoch: int | None, adapter: str | None):
    audit_dir = Path(audit_dir)

    class Handler(BaseHTTPRequestHandler):
        server_version = "GuardVPO/1.0"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _audit(self, row: dict[str, Any]) -> None:
            row.setdefault("epoch", epoch)
            row.setdefault("adapter", adapter)
            row.setdefault("model", state.model_name)
            row.setdefault("max_input_tokens", state.max_input_tokens)
            _write_audit(audit_dir, row)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, models_payload(state.model_name, os.getpid(), epoch=epoch, adapter=adapter,
                                               max_input_tokens=state.max_input_tokens))
                return
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send(404, {"error": {"message": "not found"}})
                return
            started = time.time()
            request_id = f"guard-{uuid.uuid4().hex}"
            payload = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < MAX_REQUEST_BYTES:
                    raise ValueError("request_size_outside_limit")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if payload.get("model") not in (None, state.model_name):
                    raise ValueError("wrong_guard_model_identity")
                messages = payload.get("messages")
                if not isinstance(messages, list):
                    raise ValueError("messages_must_be_list")
                max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 512)
                temperature = float(payload.get("temperature") or 0)
                response = tag_audit_response(state.generate(messages, max_tokens=max_tokens,
                                                              temperature=temperature), request_id)
                self._audit({
                    "request_id": request_id, "status": "success", "http_status": 200,
                    "response_id": response.get("id"), "elapsed_seconds": time.time() - started,
                    "request": payload, "response": response,
                })
                self._send(200, response)
            except Exception as exc:  # keep failures visible, never fake a verdict
                status = 400 if isinstance(exc, (ValueError, TypeError, KeyError, json.JSONDecodeError)) else 500
                self._audit({
                    "request_id": request_id, "status": "error", "http_status": status,
                    "elapsed_seconds": time.time() - started, "request": payload,
                    "error": {"message": f"{type(exc).__name__}: {exc}"},
                    "traceback": traceback.format_exc(),
                })
                self._send(status, {"error": {"message": f"{type(exc).__name__}: {exc}",
                                              "request_id": request_id}})

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    plan, config = load_run(run)
    if not 0 <= args.epoch <= int(config["epochs"]):
        raise ValueError("epoch_out_of_range")
    adapter = (adapter_for_epoch(run, plan, 0) if args.epoch == 0 else
               run / "checkpoints" / f"epoch_{args.epoch}")
    adapter_identity = str(adapter) if adapter else None
    if adapter:
        verify_checkpoint(adapter, expected_epoch=plan["parent_epoch"] if args.epoch == 0 else args.epoch,
                          expected_identities=None if args.epoch == 0 else checkpoint_identities(plan))
    guard_identity = (plan.get("api_identities") or {}).get("guard") or {}
    model_name = str(guard_identity.get("model") or "local-agentdog-unified")
    tokenizer, limit = tokenizer_and_limit(config)
    model = load_model(config, adapter=adapter, local_rank=0, training=False)
    state = build_state(run, model=model, tokenizer=tokenizer, model_name=model_name,
                        max_input_tokens=limit, max_new_tokens=args.max_new_tokens,
                        runtime_script="scripts/serve_agentdog.py")
    print(json.dumps({"event": "ready", "model": model_name, "port": args.port, "device": args.device,
                      "epoch": args.epoch, "adapter": adapter_identity, "server_pid": os.getpid()}), flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port),
                        make_handler(state, audit_dir=args.audit_dir, epoch=args.epoch, adapter=adapter_identity)).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
