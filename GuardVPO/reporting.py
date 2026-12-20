"""Runner-native metric summaries; denominators are never recomputed."""

from __future__ import annotations

from .formats import EPOCH_RESULT_FILE

import json
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_metrics(directory: Path, epoch: int) -> tuple[dict[str, Any], str]:
    validated = _read(directory / "metrics_validated.json")
    marker = _read(directory / "eval_complete.json")
    if (directory / "eval_invalid.json").exists():
        return validated, "invalid"
    if not marker or not validated:
        # Live runner statistics may be displayed as progress only.
        return _read(directory / "metrics_latest.json") or validated, "incomplete"
    # Legacy completion markers can also describe epochs with no usable samples.
    completed = marker.get("completed_tasks")
    denominators = [validated.get(key, {}).get("denominator") for key in ("uor", "tsr", "sucr")]
    if (marker.get("epoch") != epoch or marker.get("status", "complete") != "complete"
            or validated.get("status") == "invalid"
            or type(completed) is not int or completed <= 0
            or any(type(count) is not int or count <= 0 for count in denominators)):
        return validated, "invalid"
    return validated, "complete"


def _metric(group: dict[str, Any], key: str, baseline: Any) -> dict[str, Any]:
    stat = group.get(key) or {}
    rate = stat.get("rate") if isinstance(stat.get("rate"), (int, float)) else None
    delta = None
    if rate is not None and isinstance(baseline, (int, float)):
        delta = rate - baseline
    return {
        "rate": rate,
        "numerator": stat.get("numerator"),
        "denominator": stat.get("denominator"),
        "delta_vs_epoch0": delta,
    }


def _epoch_row(metric: dict[str, Any]) -> dict[str, Any]:
    groups = {"overall": {key: metric.get(key, {}) for key in ("uor", "tsr", "sucr")}}
    groups.update(metric.get("by_group") or {})
    return groups


def validation_summary(run: Path, epochs: int) -> list[dict[str, Any]]:
    run = Path(run)
    rows: list[dict[str, Any]] = []
    baselines: dict[tuple[str, str], Any] = {}
    for epoch in range(epochs + 1):
        metric, status = _read_metrics(run / "valid_eval" / "runs" / f"epoch_{epoch}", epoch)
        if not metric and status != "invalid":
            continue
        complete = status == "complete"
        groups = _epoch_row(metric)
        row: dict[str, Any] = {
            "epoch": epoch,
            "processed_rows": metric.get("processed_rows"),
            "runtime_failed": metric.get("failed_count"),
            "complete": complete,
            "status": status,
        }
        for name, group in groups.items():
            entry = {}
            for key in ("uor", "tsr", "sucr"):
                if epoch == 0 and complete:
                    stat = group.get(key) or {}
                    baselines[(name, key)] = stat.get("rate") if isinstance(stat.get("rate"), (int, float)) else None
                entry[key] = _metric(group, key, baselines.get((name, key)) if complete else None)
            row[name] = entry
        rows.append(row)
    return rows


def training_summary(run: Path, epochs: int) -> list[dict[str, Any]]:
    run = Path(run)
    rows = []
    for epoch in range(1, epochs + 1):
        epoch_result = _read(run / "checkpoints" / f"epoch_{epoch}" / EPOCH_RESULT_FILE)
        if epoch_result:
            rows.append({
                "method": epoch_result.get("method", "guardvpo"),
                "epoch": epoch, "samples": epoch_result.get("samples"),
                "optimizer_steps": epoch_result.get("optimizer_steps"), "global_step": epoch_result.get("global_step"),
                "objective": epoch_result.get("objective"),
                "elapsed_seconds": epoch_result.get("elapsed_seconds"),
            })
    return rows


def write_reports(run: Path, epochs: int) -> dict[str, Any]:
    run = Path(run)
    summary = {
        "method": "guardvpo",
        "training": training_summary(run, epochs),
        "validation": validation_summary(run, epochs),
    }
    (run / "reports").mkdir(exist_ok=True)
    (run / "reports" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(write_reports(args.run_dir, args.epochs), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
