from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


def normalized_fingerprint_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def sha256_text(value: str) -> str:
    return hashlib.sha256(normalized_fingerprint_text(value).encode("utf-8")).hexdigest()


def record_score(record: dict[str, Any]) -> tuple[int, int, int, str]:
    metadata = sum(record.get(k) is not None for k in ("description", "category", "published_at"))
    warning_penalty = len(record.get("_warnings", []))
    return (len((record.get("content") or "").split()), metadata, -warning_penalty, str(record.get("id")))


def exact_deduplicate(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        keys = [("id", record["id"]), ("url", record["url"]),
                ("content_sha256", sha256_text(record["content"])),
                ("title_content_sha256", sha256_text(record["title"] + "\0" + record["content"]))]
        for key in keys:
            groups[key].append(index)
    parent = list(range(len(records)))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    reasons: dict[tuple[int, int], set[str]] = defaultdict(set)
    for (kind, _), indices in groups.items():
        for other in indices[1:]:
            union(indices[0], other)
            reasons[(min(indices[0], other), max(indices[0], other))].add(kind)
    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        components[find(index)].append(index)
    kept: list[dict[str, Any]] = []
    report: list[dict[str, Any]] = []
    for indices in components.values():
        winner = max(indices, key=lambda i: record_score(records[i]))
        kept.append(records[winner])
        for loser in indices:
            if loser == winner:
                continue
            matched = set()
            for (a, b), kinds in reasons.items():
                if loser in {a, b} and winner in {a, b}:
                    matched.update(kinds)
            report.append({"kept_id": records[winner]["id"], "removed_id": records[loser]["id"],
                           "kept_source": records[winner]["source"], "removed_source": records[loser]["source"],
                           "reasons": "|".join(sorted(matched or {"transitive_exact_duplicate"}))})
    return kept, report


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _shingles(text: str, size: int) -> set[int]:
    words = _tokens(text)
    if len(words) < size:
        return {int.from_bytes(hashlib.blake2b(" ".join(words).encode(), digest_size=8).digest(), "big")} if words else set()
    return {int.from_bytes(hashlib.blake2b(" ".join(words[i:i + size]).encode(), digest_size=8).digest(), "big")
            for i in range(len(words) - size + 1)}


def _simhash(features: set[int]) -> int:
    weights = [0] * 64
    for feature in features:
        for bit in range(64):
            weights[bit] += 1 if feature & (1 << bit) else -1
    return sum((1 << bit) for bit, weight in enumerate(weights) if weight >= 0)


def near_duplicate_groups(records: list[dict[str, Any]], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    size = int(config.get("shingle_size", 5))
    max_distance = int(config.get("simhash_max_distance", 8))
    review_threshold = float(config.get("near_duplicate_review_similarity", 0.88))
    auto_threshold = float(config.get("near_duplicate_auto_similarity", 0.98))
    # A compact bottom-k sketch keeps discovery memory bounded. Candidate pairs
    # share at least one of their rare sketch values; full Jaccard is always
    # computed before a pair is reported or grouped.
    sketch_size = int(config.get("sketch_size", 64))
    rare_keys = int(config.get("rare_sketch_keys", 8))
    max_bucket = int(config.get("max_candidate_bucket", 200))
    sketches: list[tuple[int, ...]] = []
    frequency: dict[int, int] = defaultdict(int)
    for record in records:
        sketch = tuple(sorted(_shingles(record["content"], size))[:sketch_size])
        sketches.append(sketch)
        for value in sketch:
            frequency[value] += 1
    buckets: dict[int, list[int]] = defaultdict(list)
    candidates: set[tuple[int, int]] = set()
    for index, sketch in enumerate(sketches):
        keys = sorted(sketch, key=lambda value: (frequency[value], value))[:rare_keys]
        for key in keys:
            bucket = buckets[key]
            if len(bucket) <= max_bucket:
                for other in bucket:
                    candidates.add((other, index))
            if len(bucket) < max_bucket + 1:
                bucket.append(index)
    parent = list(range(len(records)))
    feature_cache: dict[int, set[int]] = {}
    def features(index: int) -> set[int]:
        if index not in feature_cache:
            feature_cache[index] = _shingles(records[index]["content"], size)
        return feature_cache[index]
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    rows: list[dict[str, Any]] = []
    for left, right in sorted(candidates):
        left_features, right_features = features(left), features(right)
        union = len(left_features | right_features)
        similarity = len(left_features & right_features) / union if union else 0.0
        if similarity < review_threshold:
            continue
        left_hash, right_hash = _simhash(left_features), _simhash(right_features)
        distance = (left_hash ^ right_hash).bit_count()
        # SimHash is an additional diagnostic/filter, never the sole evidence.
        if distance > max_distance and similarity < auto_threshold:
            continue
        decision = "auto_group" if similarity >= auto_threshold else "manual_review"
        rows.append({"id_a": records[left]["id"], "source_a": records[left]["source"],
                     "id_b": records[right]["id"], "source_b": records[right]["source"],
                     "jaccard_similarity": round(similarity, 6), "simhash_distance": distance,
                     "decision": decision})
        # All reviewed near-duplicate pairs stay in one split. Only the much
        # stricter auto threshold is eligible for removal by the caller.
        ra, rb = find(left), find(right)
        if ra != rb:
            parent[rb] = ra
    group_ids: dict[int, str] = {}
    assignment: dict[str, str] = {}
    for index, record in enumerate(records):
        root = find(index)
        group_ids.setdefault(root, f"near_{len(group_ids) + 1:06d}")
        assignment[record["id"]] = group_ids[root]
    return rows, assignment


def remove_auto_near_duplicates(records: list[dict[str, Any]], rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {record["id"]: record for record in records}
    parent = {identity: identity for identity in by_id}
    def find(identity: str) -> str:
        while parent[identity] != identity:
            parent[identity] = parent[parent[identity]]
            identity = parent[identity]
        return identity
    for row in rows:
        if row["decision"] != "auto_group":
            continue
        left, right = row["id_a"], row["id_b"]
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
    components: dict[str, list[str]] = defaultdict(list)
    for identity in by_id:
        components[find(identity)].append(identity)
    removed: set[str] = set()
    provenance: list[dict[str, Any]] = []
    for identities in components.values():
        if len(identities) < 2:
            continue
        winner = max(identities, key=lambda identity: record_score(by_id[identity]))
        for loser in identities:
            if loser == winner:
                continue
            removed.add(loser)
            similarity = max((row["jaccard_similarity"] for row in rows
                              if {row["id_a"], row["id_b"]} <= set(identities)), default=None)
            provenance.append({"kept_id": winner, "removed_id": loser,
                               "kept_source": by_id[winner]["source"],
                               "removed_source": by_id[loser]["source"],
                               "reasons": f"near_duplicate_jaccard:{similarity}"})
    return [record for record in records if record["id"] not in removed], provenance


def enrich_near_duplicate_rows(rows: list[dict[str, Any]],
                               records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach review context without modifying the canonical dataset records."""
    by_id = {record["id"]: record for record in records}
    enriched: list[dict[str, Any]] = []
    for row in rows:
        left = by_id.get(row["id_a"], {})
        right = by_id.get(row["id_b"], {})
        item = dict(row)
        item.update({
            "url_a": left.get("url"),
            "title_a": left.get("title"),
            "content_a": left.get("content"),
            "url_b": right.get("url"),
            "title_b": right.get("title"),
            "content_b": right.get("content"),
        })
        enriched.append(item)
    return enriched
