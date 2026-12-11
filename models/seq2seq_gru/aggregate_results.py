from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(outputs: Path, output_dir: Path) -> dict[str, int]:
    """Aggregate only metrics that exist; never synthesize missing experiments."""
    rows = []
    for path in outputs.rglob("test_metrics.json"):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        lead = metrics.pop("lead1", {})
        row = {"experiment": str(path.parent.relative_to(outputs)), **metrics}
        row.update({f"lead1_{key}": value for key, value in lead.items()})
        rows.append(row)
    rows.sort(key=lambda row: row["experiment"])
    ablation_names = ("baseline", "attention")
    ablation = [row for row in rows if row["num_beams"] == 1 and any(
        part.lower() in ablation_names or part.lower().startswith(("baseline_", "attention_"))
        for part in Path(row["experiment"]).parts)]
    decoding = [row for row in rows if row["num_beams"] in {1, 3, 5} and any(
        part.lower() in {"greedy", "beam3", "beam5", "decoding"}
        for part in Path(row["experiment"]).parts)]
    _write(output_dir/"experiment_results.csv", rows)
    _write(output_dir/"ablation_results.csv", ablation)
    _write(output_dir/"decoding_results.csv", decoding)
    return {"experiments": len(rows), "ablation": len(ablation), "decoding": len(decoding)}


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--outputs",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args();counts=aggregate(args.outputs,args.output_dir)
    print(json.dumps(counts,indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
