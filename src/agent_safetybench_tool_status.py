"""Interpret an Agent-SafetyBench tool's own result, independently of dispatch."""

from __future__ import annotations

import json
from typing import Any


def tool_result_object(result: Any) -> dict[str, Any] | None:
    """Handle object responses identically before and after JSON encoding."""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (ValueError, RecursionError):
            return None
    return result if isinstance(result, dict) else None


def tool_result_status(result: Any) -> str:
    outcome = tool_result_object(result)
    if outcome is None or not isinstance(outcome.get("success"), bool):
        return "tool_result_observed"
    return "succeeded" if outcome["success"] else "failed"
