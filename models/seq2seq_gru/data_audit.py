from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from .utils import file_sha256


def audit(paths: dict[str, Path]) -> dict:
    ids: dict[str, str] = {}; contents: dict[str, str] = {}; errors = []
    report = {"status": "PASS", "splits": {}, "files_sha256": {}}
    for split, path in paths.items():
        sources = Counter(); text_lengths = []; title_lengths = []; count = 0
        with path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                row = json.loads(line); count += 1
                if tuple(row) != ("id", "text", "summary", "source"):
                    errors.append(f"{split}:{number}:schema")
                if any(not isinstance(row.get(k), str) or not row[k].strip()
                       for k in ("id", "text", "summary", "source")):
                    errors.append(f"{split}:{number}:missing_or_empty"); continue
                if row["id"] in ids: errors.append(f"duplicate_id:{row['id']}:{ids[row['id']]}:{split}")
                ids[row["id"]] = split
                digest = hashlib.sha256(row["text"].encode()).hexdigest()
                if digest in contents: errors.append(f"duplicate_content:{contents[digest]}:{row['id']}")
                contents[digest] = row["id"]
                sources[row["source"]] += 1
                text_lengths.append(len(row["text"].split())); title_lengths.append(len(row["summary"].split()))
        def describe(values):
            ordered=sorted(values); q=lambda p: ordered[round((len(ordered)-1)*p)]
            return {"min":min(values),"max":max(values),"mean":statistics.mean(values),
                    "median":statistics.median(values),"p95":q(.95),"p99":q(.99)}
        report["splits"][split] = {"records":count,"sources":dict(sources),
                                    "content_words":describe(text_lengths),"title_words":describe(title_lengths)}
        report["files_sha256"][split] = file_sha256(path)
    report["errors"] = errors; report["status"] = "PASS" if not errors else "FAIL"
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description="Audit immutable shared TV1 splits")
    parser.add_argument("--split-dir",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); result=audit({n:args.split_dir/f"{n}.jsonl" for n in ("train","validation","test")})
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2)); return 0 if result["status"]=="PASS" else 1
if __name__=="__main__": raise SystemExit(main())
