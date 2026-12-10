from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from typing import Any


def split_records(records: list[dict[str, Any]], group_by_id: dict[str, str],
                  ratios: dict[str, float], seed: int) -> dict[str, list[dict[str, Any]]]:
    names = ("train", "validation", "test")
    if abs(sum(float(ratios[name]) for name in names) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[group_by_id.get(record["id"], record["id"])].append(record)
    strata: dict[tuple[str, str], list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for group_id, members in grouped.items():
        sources = Counter(item["source"] for item in members)
        categories = Counter(item["category"] for item in members)
        strata[(sources.most_common(1)[0][0], categories.most_common(1)[0][0])].append((group_id, members))
    result = {name: [] for name in names}
    totals = {name: 0 for name in names}
    target = {name: len(records) * float(ratios[name]) for name in names}
    rng = random.Random(seed)
    for stratum in sorted(strata):
        groups = strata[stratum]
        groups.sort(key=lambda item: hashlib.sha256(f"{seed}:{item[0]}".encode()).hexdigest())
        rng.shuffle(groups)
        local_target = {name: sum(len(m) for _, m in groups) * float(ratios[name]) for name in names}
        local = {name: 0 for name in names}
        for _, members in sorted(groups, key=lambda item: (-len(item[1]), item[0])):
            chosen = min(names, key=lambda name: (
                local[name] / max(local_target[name], 1e-9),
                totals[name] / max(target[name], 1e-9), names.index(name)))
            result[chosen].extend(members)
            local[chosen] += len(members)
            totals[chosen] += len(members)
    for name in names:
        result[name].sort(key=lambda record: record["id"])
    return result


def leakage_statistics(splits: dict[str, list[dict[str, Any]]], group_by_id: dict[str, str]) -> dict[str, Any]:
    id_splits: dict[str, set[str]] = defaultdict(set)
    url_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    for name, records in splits.items():
        for record in records:
            id_splits[record["id"]].add(name)
            url_splits[record["url"]].add(name)
            group_splits[group_by_id.get(record["id"], record["id"])].add(name)
    return {
        "ids_across_splits": sum(len(v) > 1 for v in id_splits.values()),
        "urls_across_splits": sum(len(v) > 1 for v in url_splits.values()),
        "duplicate_groups_across_splits": sum(len(v) > 1 for v in group_splits.values()),
    }

