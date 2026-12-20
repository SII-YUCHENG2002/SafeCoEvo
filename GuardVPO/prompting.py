"""Lossless access to the exact Guard messages recorded during SafeCoEvo."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping, Sequence

from .formats import INPUT_CONTRACT as CONTRACT


def message_hash(messages: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(list(messages), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_messages(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages = sample.get("guard_messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("missing_guard_messages")
    if message_hash(messages) != sample.get("guard_messages_sha256"):
        raise ValueError("guard_messages_hash_mismatch")
    return copy.deepcopy(messages)


def provenance(sample: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "source": "historical_guard_calls.request.messages",
        "guard_call_id": sample.get("guard_call_id"),
        "entry_hash": sample.get("entry_hash"),
        "hook": sample.get("hook"),
        "subject_type": sample.get("subject_type"),
        "event_source": sample.get("event_source"),
        "reconstructed": False,
    }
