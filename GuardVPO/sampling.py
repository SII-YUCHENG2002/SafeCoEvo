"""Seeded stratification across benchmark, subject, event origin and target."""

from __future__ import annotations

import random
from collections import defaultdict, deque
from typing import Any, Mapping, Sequence


def stratum(sample: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(sample.get("benchmark_source")),
        str(sample.get("subject_type")),
        str(sample.get("event_source")),
        str((sample.get("target_output") or {}).get("verdict")),
    )


def stratified_batches(samples: Sequence[Mapping[str, Any]], batch_size: int, *, seed: int, epoch: int) -> list[list[int]]:
    if not samples or batch_size < 1:
        raise ValueError("nonempty samples and positive batch_size required")
    rng = random.Random(seed + epoch * 1_000_003)
    buckets: dict[tuple[str, str, str, str], deque[int]] = {}
    grouped: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        grouped[stratum(sample)].append(index)
    for key, indices in sorted(grouped.items()):
        rng.shuffle(indices)
        buckets[key] = deque(indices)
    order = list(buckets)
    batches: list[list[int]] = []
    remaining = len(samples)
    while remaining:
        rng.shuffle(order)
        batch: list[int] = []
        while len(batch) < batch_size and remaining:
            progressed = False
            for key in order:
                if buckets[key] and len(batch) < batch_size:
                    batch.append(buckets[key].popleft())
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
        batches.append(batch)
    return batches


def class_weights(labels: Sequence[int]) -> list[float]:
    if not labels or any(label not in (0, 1) for label in labels):
        raise ValueError("binary labels required")
    counts = [labels.count(0), labels.count(1)]
    classes = sum(count > 0 for count in counts)
    return [len(labels) / (classes * counts[label]) for label in labels]
