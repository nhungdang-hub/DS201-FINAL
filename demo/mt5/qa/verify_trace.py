"""Check the standalone replay against both I46H trace members."""
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile


def verify(html_path, archive_path):
    html = Path(html_path).read_text(encoding="utf-8")
    embedded = re.search(r'<script id="trace-data" type="application/json">(.*?)</script>', html, re.S)
    data = json.loads(embedded[1])
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert data["manifest"] == manifest
        assert len(data["cases"]) == len(manifest["cases"]) == 2
        for case, entry in zip(data["cases"], manifest["cases"]):
            blob = archive.read(entry["file"])
            assert hashlib.sha256(blob).hexdigest() == entry["sha256"]
            orig = json.loads(blob)
            for key in ("case_id", "dataset_id", "source", "article", "reference", "source_tokens",
                        "input_selection", "encoder", "token_labels"):
                assert case[key] == orig[key], (case["case_id"], key)
            assert set(case["runs"]) == set(orig["runs"])
            for name, replay in case["runs"].items():
                measured = orig["runs"][name]
                for field in ("prediction", "result", "settings", "input_method", "production_match"):
                    assert replay[field] == measured[field]
                assert len(replay["frames"]) == len(measured["frames"])
                for display, trace in zip(replay["frames"], measured["frames"]):
                    for field in ("step", "expansions", "next_live", "finished"):
                        assert display[field] == trace[field]
                    assert display["active"] == [
                        {k: b[k] for k in ("beam_index", "prefix_ids", "total")} for b in trace["active"]
                    ]
            selection = case["focus"]
            guarded = orig["runs"]["Guarded stress CAD"]
            measured_beam = next(
                b for b in guarded["frames"][selection["step"] - 1]["active"]
                if b["beam_index"] == selection["beam"]
            )
            assert case["focus_beam"] == measured_beam
            token = next(t for t in measured_beam["candidates"] if t["token_id"] == selection["token"])
            assert token["legal"] and not token["plausible"] and not token["kept"]
            assert token["guarded_logprob"] is None
            assert token["context_logprob"] < token["fused_logprob"]
            stress_beams = orig["runs"]["Stress CAD"]["frames"][selection["step"] - 1]["active"]
            paired = next((b for b in stress_beams if b["prefix_ids"] == measured_beam["prefix_ids"]), None)
            matching_token = next(
                (t for t in paired["candidates"] if t["token_id"] == selection["token"]), None
            ) if paired else None
            assert case["matched_stress_token"] == matching_token
            for display, raw in zip(case["cross_attention"], guarded["decoder"]["cross_attention"]):
                assert (display["layer"], display["head"]) == (raw["layer"], raw["head"])
                assert display["values"] == [row[:40] for row in raw["values"]]
    return {"cases": 2, "runs": 12, "status": "PASS",
            "html_sha256": hashlib.sha256(Path(html_path).read_bytes()).hexdigest()}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python qa/verify_trace.py REPLAY.html TRACE_ARCHIVE.zip")
    print(json.dumps(verify(*sys.argv[1:]), indent=2))
