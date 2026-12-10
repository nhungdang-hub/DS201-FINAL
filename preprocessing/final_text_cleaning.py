from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from .loaders import iter_records
from .quality_filter import _comparable
from .reports import file_sha256, write_json
from .schema import CANONICAL_FIELDS, TRAINING_FIELDS, to_training_record, validate_canonical


TAG_RE = re.compile(r"<!--.*?-->|</?[A-Za-z][^>]*>", re.DOTALL)
ENTITY_RE = re.compile(r"&(?:#[0-9]+|#x[0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]+);")
LITERAL_ESCAPE_RE = re.compile(r"(?:\\r\\n|\\n|\\r|\\t)")
LITERAL_SLASH_N_RE = re.compile(r"(?<!\w)/n(?!\w)", re.IGNORECASE)
HORIZONTAL_SPACE_RE = re.compile(r"[^\S\r\n]+")
MULTI_SPACE_RE = re.compile(r" {2,}")
MULTI_BLANK_RE = re.compile(r"\n{2,}")
INVISIBLE = {"\u180e", "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"}
TEXT_FIELDS = ("title", "content", "description")


def _real_entities(value: str) -> list[str]:
    return [token for token in ENTITY_RE.findall(value) if html.unescape(token) != token]


def _rows(path: Path) -> list[dict[str, Any]]:
    return [row for _, row in iter_records(path)]


def _issues(value: str | None, block: bool) -> Counter[str]:
    issues: Counter[str] = Counter()
    if not value:
        return issues
    if TAG_RE.search(value):
        issues["html_tags"] += 1
    if _real_entities(value):
        issues["html_entities"] += 1
    if LITERAL_ESCAPE_RE.search(value):
        issues["literal_backslash_escape"] += 1
    if LITERAL_SLASH_N_RE.search(value):
        issues["literal_slash_n"] += 1
    if "\r" in value:
        issues["carriage_return"] += 1
    if "\t" in value:
        issues["tab"] += 1
    if any(character.isspace() and character not in {" ", "\n", "\r", "\t"}
           for character in value):
        issues["unicode_whitespace"] += 1
    if "\ufeff" in value:
        issues["bom"] += 1
    if any(character in INVISIBLE or unicodedata.category(character) == "Cf"
           for character in value):
        issues["hidden_unicode"] += 1
    if any(unicodedata.category(character) in {"Cc", "Cs"}
           and character not in {"\n", "\r", "\t"} for character in value):
        issues["control_character"] += 1
    if unicodedata.normalize("NFC", value) != value:
        issues["non_nfc"] += 1
    if value != value.strip():
        issues["edge_whitespace"] += 1
    if MULTI_SPACE_RE.search(value) or (not block and "\n" in value):
        issues["excess_whitespace"] += 1
    if block and MULTI_BLANK_RE.search(value.replace("\r\n", "\n")):
        issues["excess_blank_lines"] += 1
    return issues


def _unescape(value: str) -> str:
    for _ in range(3):
        decoded = html.unescape(value)
        if decoded == value:
            break
        value = decoded
    return value


def _replace_invisible(value: str) -> str:
    output: list[str] = []
    for index, character in enumerate(value):
        hidden = character in INVISIBLE or unicodedata.category(character) in {"Cf", "Cs"}
        if not hidden:
            output.append(character)
            continue
        before = value[index - 1] if index else ""
        after = value[index + 1] if index + 1 < len(value) else ""
        if (character == "\u200b" and before and after
                and before.isalnum() and after.isalnum()):
            output.append(" ")
    return "".join(output)


def _replace_controls(value: str) -> str:
    return "".join(
        " " if unicodedata.category(character) == "Cc" and character != "\n" else character
        for character in value
    )


def clean_text(value: str | None, block: bool) -> str | None:
    if value is None:
        return None
    value = _unescape(str(value))
    value = value.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    value = value.replace("\\t", " ")
    value = LITERAL_SLASH_N_RE.sub("\n", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    if TAG_RE.search(value):
        soup = BeautifulSoup(value, "html.parser")
        for element in soup(["script", "style", "noscript"]):
            element.decompose()
        value = soup.get_text("\n" if block else " ")
    value = _replace_controls(_replace_invisible(value))
    value = unicodedata.normalize("NFC", value)
    if not block:
        value = re.sub(r"\s+", " ", value).strip()
        return value or None
    lines: list[str] = []
    for raw_line in value.split("\n"):
        line = HORIZONTAL_SPACE_RE.sub(" ", raw_line).strip()
        if line:
            lines.append(line)
    result = "\n".join(lines).strip()
    return result or None


def _scan_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    issue_counts: Counter[str] = Counter()
    affected_records: set[str] = set()
    affected_fields: Counter[str] = Counter()
    for row in records:
        for field in TEXT_FIELDS:
            value = row.get(field)
            field_issues = _issues(value, block=field == "content")
            if field_issues:
                affected_records.add(row["id"])
                affected_fields[field] += 1
                issue_counts.update(field_issues)
    return {
        "records_with_issues": len(affected_records),
        "fields_with_issues": dict(sorted(affected_fields.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
    }


def _change_excerpt(before: str | None, after: str | None, radius: int = 180) -> tuple[str | None, str | None]:
    if before is None or after is None:
        return before, after
    limit = min(len(before), len(after))
    index = next((i for i in range(limit) if before[i] != after[i]), limit)
    start = max(0, index - radius)
    return before[start:index + radius], after[start:index + radius]


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    temporary = path.with_name(path.name + ".text-cleaning.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(
                {field: row.get(field) for field in fields}, ensure_ascii=False,
                separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _backup_release(release: Path, backup: Path) -> dict[str, Any]:
    if backup.exists():
        raise FileExistsError(f"Backup already exists; refusing overwrite: {backup}")
    release_resolved = release.resolve()
    backup_resolved = backup.resolve()
    if release_resolved == backup_resolved or release_resolved in backup_resolved.parents:
        raise ValueError("Backup target must be outside the release directory")
    shutil.copytree(release, backup, copy_function=shutil.copy2)
    files = {
        str(path.relative_to(backup)): file_sha256(path)
        for path in sorted(backup.rglob("*")) if path.is_file()
    }
    result = {
        "backup_type": "pre_final_text_cleaning",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_release": str(release.resolve()),
        "backup_root": str(backup.resolve()),
        "files": files,
    }
    write_json(backup / "text_cleaning_backup_manifest.json", result)
    return result


def restore_backup(release: Path, backup: Path) -> dict[str, Any]:
    manifest_path = backup / "text_cleaning_backup_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Backup manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored = 0
    for relative, expected in manifest["files"].items():
        source = backup / relative
        target = release / relative
        if not source.is_file() or file_sha256(source) != expected:
            raise ValueError(f"Backup file missing or corrupt: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        restored += 1
    failed = [
        relative for relative, expected in manifest["files"].items()
        if file_sha256(release / relative) != expected
    ]
    stale_report = release / "reports/text_cleaning_report.json"
    if stale_report.exists() and "reports\\text_cleaning_report.json" not in manifest["files"]:
        stale_report.unlink()
    return {
        "status": "PASS" if not failed else "FAIL",
        "restored_files": restored,
        "hash_mismatches": failed,
        "stale_report_removed": not stale_report.exists(),
    }


def _refresh_zip(release: Path) -> dict[str, Any] | None:
    archive = release / "dataset_splits_v1_1.zip"
    if not archive.exists():
        return None
    temporary = archive.with_suffix(".zip.text-cleaning.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as handle:
        for split in ("train", "validation", "test"):
            source = release / "splits" / f"{split}.jsonl"
            handle.write(source, arcname=source.name)
    os.replace(temporary, archive)
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
    return {"path": str(archive.resolve()), "entries": names, "sha256": file_sha256(archive)}


def finalize_interrupted(release: Path, backup: Path, max_examples: int = 20) -> dict[str, Any]:
    before = _rows(backup / "processed/unified_clean.jsonl")
    current = _rows(release / "processed/unified_clean.jsonl")
    if len(before) != len(current):
        raise ValueError("Record count changed in interrupted cleaning")
    before_by_id = {row["id"]: row for row in before}
    current_by_id = {row["id"]: row for row in current}
    if set(before_by_id) != set(current_by_id) or len(current_by_id) != len(current):
        raise ValueError("ID set changed in interrupted cleaning")

    changed_records: set[str] = set()
    change_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    for identity, original in before_by_id.items():
        cleaned = current_by_id[identity]
        for field in CANONICAL_FIELDS:
            if field in TEXT_FIELDS:
                expected = clean_text(original.get(field), block=field == "content")
                if cleaned.get(field) != expected:
                    raise ValueError(f"Interrupted output differs from final rule: {identity}:{field}")
                if original.get(field) != cleaned.get(field):
                    changed_records.add(identity)
                    change_counts[field] += 1
                    if len(examples) < max_examples:
                        before_excerpt, after_excerpt = _change_excerpt(
                            original.get(field), cleaned.get(field))
                        examples.append({
                            "id": identity, "field": field,
                            "before": before_excerpt, "after": after_excerpt,
                            "issues": sorted(_issues(original.get(field), block=field == "content")),
                        })
            elif cleaned.get(field) != original.get(field):
                raise ValueError(f"Protected field changed: {identity}:{field}")
        errors = validate_canonical(cleaned)
        if errors:
            raise ValueError(f"Invalid cleaned record {identity}: {errors}")

    after_scan = _scan_records(current)
    if after_scan["records_with_issues"]:
        raise ValueError(f"Text issues remain after interrupted cleaning: {after_scan}")
    urls = [row["url"] for row in current]
    if len(set(urls)) != len(urls):
        raise ValueError("Duplicate URLs after interrupted cleaning")
    leakage = [
        row["id"] for row in current
        if row["content"].splitlines()
        and _comparable(row["content"].splitlines()[0]) == _comparable(row["title"])
    ]
    if leakage:
        raise ValueError(f"Title leakage after interrupted cleaning: {leakage}")

    expected_training = [to_training_record(row) for row in current]
    actual_training = _rows(release / "processed/training_ready.jsonl")
    if actual_training != expected_training:
        raise ValueError("training_ready is not synchronized with cleaned canonical data")
    split_counts: dict[str, int] = {}
    split_ids: set[str] = set()
    for name in ("train", "validation", "test"):
        old_split = _rows(backup / "splits" / f"{name}.jsonl")
        new_split = _rows(release / "splits" / f"{name}.jsonl")
        expected = [to_training_record(current_by_id[row["id"]]) for row in old_split]
        if new_split != expected:
            raise ValueError(f"Split content/order changed unexpectedly: {name}")
        ids = {row["id"] for row in new_split}
        if split_ids & ids:
            raise ValueError(f"Cross-split IDs after cleaning: {name}")
        split_ids.update(ids)
        split_counts[name] = len(new_split)
    if split_ids != set(current_by_id):
        raise ValueError("Split membership does not cover canonical data")

    fingerprints_before = {(row["title"], row["content"]) for row in before}
    fingerprints_after = {(row["title"], row["content"]) for row in current}
    exact_before = len(before) - len(fingerprints_before)
    exact_after = len(current) - len(fingerprints_after)
    if exact_after > exact_before:
        raise ValueError("Cleaning introduced an exact title/content duplicate")

    zip_summary = _refresh_zip(release)
    report = {
        "status": "PASS",
        "operation": "final_text_cleaning_only",
        "resumed_after_interrupted_zip_step": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "release": str(release.resolve()),
        "backup": str(backup.resolve()),
        "backup_file_count": len(json.loads(
            (backup / "text_cleaning_backup_manifest.json").read_text(encoding="utf-8"))["files"]),
        "records": len(current),
        "split_counts": split_counts,
        "records_modified": len(changed_records),
        "fields_modified": dict(sorted(change_counts.items())),
        "issues_before": _scan_records(before),
        "issues_after": after_scan,
        "examples": examples,
        "integrity": {
            "record_count_unchanged": True,
            "split_membership_unchanged": True,
            "protected_fields_unchanged": True,
            "empty_title_or_content": 0,
            "duplicate_ids": len(current) - len(current_by_id),
            "duplicate_urls": len(urls) - len(set(urls)),
            "exact_title_content_duplicates_before": exact_before,
            "exact_title_content_duplicates_after": exact_after,
            "title_leakage_after": len(leakage),
            "cross_split_ids": 0,
        },
        "zip": zip_summary,
        "pipeline_steps_rerun": [],
        "dataset_frozen": False,
    }
    report_path = release / "reports/text_cleaning_report.json"
    write_json(report_path, report)
    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_files = sorted(
        path for path in release.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "release_audit.json"}
        and not path.name.endswith(".text-cleaning.tmp")
    )
    manifest["outputs"] = {str(path.resolve()): file_sha256(path) for path in output_files}
    manifest["final_text_cleaning"] = {
        "status": "PASS", "applied_at_utc": report["created_at_utc"],
        "report": str(report_path.resolve()), "report_sha256": file_sha256(report_path),
        "backup": str(backup.resolve()), "records_modified": len(changed_records),
        "record_count_unchanged": True, "split_membership_unchanged": True,
        "dataset_frozen": False,
    }
    write_json(manifest_path, manifest)
    report["manifest_sha256"] = file_sha256(manifest_path)
    return report


def refresh_report_stats(release: Path, backup: Path) -> dict[str, Any]:
    report_path = release / "reports/text_cleaning_report.json"
    manifest_path = release / "manifest.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    before_scan = _scan_records(_rows(backup / "processed/unified_clean.jsonl"))
    after_scan = _scan_records(_rows(release / "processed/unified_clean.jsonl"))
    if after_scan["records_with_issues"]:
        raise ValueError(f"Issues remain while refreshing report: {after_scan}")
    report["issues_before"] = before_scan
    report["issues_after"] = after_scan
    write_json(report_path, report)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report_hash = file_sha256(report_path)
    manifest["outputs"][str(report_path.resolve())] = report_hash
    manifest["final_text_cleaning"]["report_sha256"] = report_hash
    write_json(manifest_path, manifest)
    return {
        "status": "PASS",
        "issues_before": before_scan,
        "issues_after": after_scan,
        "report_sha256": report_hash,
        "manifest_sha256": file_sha256(manifest_path),
    }


def repack_cleaned_splits(release: Path) -> dict[str, Any]:
    report_path = release / "reports/text_cleaning_report.json"
    manifest_path = release / "manifest.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Text-cleaning report missing: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS" or report.get("issues_after", {}).get("records_with_issues") != 0:
        raise ValueError("Release is not a validated cleaned release")
    zip_summary = _refresh_zip(release)
    if zip_summary is None:
        raise FileNotFoundError("Expected dataset_splits_v1_1.zip in release")
    archive = Path(zip_summary["path"])
    with zipfile.ZipFile(archive) as handle:
        corrupt = handle.testzip()
        names = handle.namelist()
    if corrupt or names != ["train.jsonl", "validation.jsonl", "test.jsonl"]:
        raise ValueError(f"Invalid repacked ZIP: corrupt={corrupt}, entries={names}")
    report["zip"] = zip_summary
    write_json(report_path, report)
    report_hash = file_sha256(report_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][str(archive.resolve())] = zip_summary["sha256"]
    manifest["outputs"][str(report_path.resolve())] = report_hash
    manifest["final_text_cleaning"]["report_sha256"] = report_hash
    write_json(manifest_path, manifest)
    return {
        "status": "PASS", "zip": zip_summary, "corrupt_entry": corrupt,
        "report_sha256": report_hash, "manifest_sha256": file_sha256(manifest_path),
    }


def run(release: Path, backup: Path, max_examples: int = 20,
        reuse_backup: bool = False) -> dict[str, Any]:
    canonical_path = release / "processed/unified_clean.jsonl"
    training_path = release / "processed/training_ready.jsonl"
    split_paths = {name: release / "splits" / f"{name}.jsonl"
                   for name in ("train", "validation", "test")}
    canonical = _rows(canonical_path)
    training_ids_before = [row["id"] for _, row in iter_records(training_path)]
    split_ids = {
        name: [row["id"] for _, row in iter_records(path)]
        for name, path in split_paths.items()
    }
    by_id = {row["id"]: row for row in canonical}
    if len(by_id) != len(canonical):
        raise ValueError("Duplicate IDs in canonical release before cleaning")
    if set(training_ids_before) != set(by_id) or len(training_ids_before) != len(by_id):
        raise ValueError("training_ready IDs do not match canonical release")
    if len(set().union(*(set(ids) for ids in split_ids.values()))) != len(canonical):
        raise ValueError("Split IDs are missing or overlap before cleaning")
    if set().union(*(set(ids) for ids in split_ids.values())) != set(by_id):
        raise ValueError("Split membership does not match canonical release")

    if reuse_backup:
        backup_manifest = backup / "text_cleaning_backup_manifest.json"
        if not backup_manifest.is_file():
            raise FileNotFoundError(f"Reusable backup manifest missing: {backup_manifest}")
        backup_summary = json.loads(backup_manifest.read_text(encoding="utf-8"))
        mismatches = []
        for relative, expected in backup_summary["files"].items():
            current = release / relative
            if not current.is_file() or file_sha256(current) != expected:
                mismatches.append(relative)
        if mismatches:
            raise ValueError(f"Release changed since reusable backup: {mismatches}")
    else:
        backup_summary = _backup_release(release, backup)
    before_scan = _scan_records(canonical)
    examples: list[dict[str, Any]] = []
    change_counts: Counter[str] = Counter()
    changed_records: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    for row in canonical:
        item = dict(row)
        for field in TEXT_FIELDS:
            before = item.get(field)
            after = clean_text(before, block=field == "content")
            if before != after:
                changed_records.add(item["id"])
                change_counts[field] += 1
                if len(examples) < max_examples:
                    before_excerpt, after_excerpt = _change_excerpt(before, after)
                    examples.append({
                        "id": item["id"], "field": field,
                        "before": before_excerpt,
                        "after": after_excerpt,
                        "issues": sorted(_issues(before, block=field == "content")),
                    })
            item[field] = after
        errors = validate_canonical(item)
        if errors:
            raise ValueError(f"Invalid record after cleaning {item['id']}: {errors}")
        for field in CANONICAL_FIELDS:
            if field not in TEXT_FIELDS and item.get(field) != row.get(field):
                raise ValueError(f"Protected field changed: {item['id']}:{field}")
        cleaned.append(item)

    cleaned_by_id = {row["id"]: row for row in cleaned}
    after_scan = _scan_records(cleaned)
    if after_scan["records_with_issues"]:
        raise ValueError(f"Text issues remain after cleaning: {after_scan}")
    if any(not row["title"] or not row["content"] for row in cleaned):
        raise ValueError("Cleaning created an empty title or content")
    urls = [row["url"] for row in cleaned]
    if len(set(urls)) != len(urls):
        raise ValueError("Duplicate URLs exist after cleaning")
    fingerprints_before = {(row["title"], row["content"]) for row in canonical}
    fingerprints_after = {(row["title"], row["content"]) for row in cleaned}
    exact_duplicates_before = len(canonical) - len(fingerprints_before)
    exact_duplicates_after = len(cleaned) - len(fingerprints_after)
    if exact_duplicates_after > exact_duplicates_before:
        raise ValueError("Cleaning introduced an exact title/content duplicate")
    leakage = [
        row["id"] for row in cleaned
        if row["content"].splitlines()
        and _comparable(row["content"].splitlines()[0]) == _comparable(row["title"])
    ]
    if leakage:
        raise ValueError(f"Title leakage after cleaning: {leakage}")

    training = [to_training_record(row) for row in cleaned]
    splits = {
        name: [to_training_record(cleaned_by_id[identity]) for identity in ids]
        for name, ids in split_ids.items()
    }
    _write_jsonl_atomic(canonical_path, cleaned, CANONICAL_FIELDS)
    _write_jsonl_atomic(training_path, training, TRAINING_FIELDS)
    for name, path in split_paths.items():
        _write_jsonl_atomic(path, splits[name], TRAINING_FIELDS)
    zip_summary = _refresh_zip(release)

    report = {
        "status": "PASS",
        "operation": "final_text_cleaning_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "release": str(release.resolve()),
        "backup": str(backup.resolve()),
        "backup_file_count": len(backup_summary["files"]),
        "records": len(cleaned),
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "records_modified": len(changed_records),
        "fields_modified": dict(sorted(change_counts.items())),
        "issues_before": before_scan,
        "issues_after": after_scan,
        "examples": examples,
        "integrity": {
            "record_count_unchanged": len(cleaned) == len(canonical),
            "split_membership_unchanged": all(
                [row["id"] for row in splits[name]] == split_ids[name] for name in splits),
            "protected_fields_unchanged": True,
            "empty_title_or_content": 0,
            "duplicate_ids": len(cleaned) - len(cleaned_by_id),
            "duplicate_urls": len(urls) - len(set(urls)),
            "exact_title_content_duplicates_before": exact_duplicates_before,
            "exact_title_content_duplicates_after": exact_duplicates_after,
            "title_leakage_after": len(leakage),
            "cross_split_ids": 0,
        },
        "zip": zip_summary,
        "pipeline_steps_rerun": [],
        "dataset_frozen": False,
    }
    report_path = release / "reports/text_cleaning_report.json"
    write_json(report_path, report)

    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_files = sorted(
        path for path in release.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "release_audit.json"}
    )
    manifest["outputs"] = {str(path.resolve()): file_sha256(path) for path in output_files}
    manifest["final_text_cleaning"] = {
        "status": "PASS",
        "applied_at_utc": report["created_at_utc"],
        "report": str(report_path.resolve()),
        "report_sha256": file_sha256(report_path),
        "backup": str(backup.resolve()),
        "records_modified": len(changed_records),
        "record_count_unchanged": True,
        "split_membership_unchanged": True,
        "dataset_frozen": False,
    }
    write_json(manifest_path, manifest)
    report["manifest_sha256"] = file_sha256(manifest_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Final text cleaning for a versioned release")
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--reuse-backup", action="store_true")
    parser.add_argument("--restore-only", action="store_true")
    parser.add_argument("--finalize-interrupted", action="store_true")
    parser.add_argument("--refresh-report-stats", action="store_true")
    parser.add_argument("--repack-zip", action="store_true")
    args = parser.parse_args()
    if args.restore_only:
        result = restore_backup(args.release.resolve(), args.backup.resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "PASS" else 1
    if args.finalize_interrupted:
        result = finalize_interrupted(
            args.release.resolve(), args.backup.resolve(), args.max_examples)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "PASS" else 1
    if args.refresh_report_stats:
        result = refresh_report_stats(args.release.resolve(), args.backup.resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "PASS" else 1
    if args.repack_zip:
        result = repack_cleaned_splits(args.release.resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "PASS" else 1
    result = run(
        args.release.resolve(), args.backup.resolve(), args.max_examples,
        reuse_backup=args.reuse_backup)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
