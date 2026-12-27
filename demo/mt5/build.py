"""Build the offline HTML from the original I46H trace archive."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
FOCUS = {"case_01": (23, 0, 291), "case_02": (1, 0, 140014)}
SEARCH_FIELDS = ("step", "expansions", "next_live", "finished")
ACTIVE_FIELDS = ("beam_index", "prefix_ids", "total")
RAW_FIELDS = ("case_id", "dataset_id", "source", "article", "reference", "source_tokens",
              "input_selection", "encoder", "token_labels")


def trace_view(zip_path):
    with ZipFile(zip_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        cases = []
        for entry in manifest["cases"]:
            raw = archive.read(entry["file"])
            if sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"Trace hash mismatch: {entry['file']}")
            source = json.loads(raw)
            case = {key: source[key] for key in RAW_FIELDS}
            step, beam, token = FOCUS[case["case_id"]]
            case["focus"] = {"step": step, "beam": beam, "token": token}
            case["runs"] = {}
            for name, run in source["runs"].items():
                frames = []
                for frame in run["frames"]:
                    snapshot = {key: frame[key] for key in SEARCH_FIELDS}
                    snapshot["active"] = [
                        {key: active[key] for key in ACTIVE_FIELDS} for active in frame["active"]
                    ]
                    frames.append(snapshot)
                case["runs"][name] = {key: run[key] for key in (
                    "settings", "result", "prediction", "input_method", "production_match"
                )}
                case["runs"][name]["frames"] = frames
            measured = source["runs"]["Guarded stress CAD"]["frames"][step - 1]
            case["focus_beam"] = next(b for b in measured["active"] if b["beam_index"] == beam)
            vanilla = source["runs"]["Stress CAD"]["frames"][step - 1]
            matching = next((b for b in vanilla["active"]
                             if b["prefix_ids"] == case["focus_beam"]["prefix_ids"]), None)
            case["matched_stress_token"] = next(
                (c for c in matching["candidates"] if c["token_id"] == token), None
            ) if matching else None
            decoder = source["runs"]["Guarded stress CAD"]["decoder"]
            case["cross_attention"] = [
                {**head, "values": [row[:40] for row in head["values"]]}
                for head in decoder["cross_attention"]
            ]
            cases.append(case)
    checkpoint = json.loads((ROOT / "checkpoint.json").read_text(encoding="utf-8"))
    if checkpoint["checkpoint_zip_sha256"] != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint metadata does not match the trace manifest")
    return {"manifest": manifest, "cases": cases, "checkpoint": checkpoint}


def build(zip_path, output):
    data = json.dumps(trace_view(zip_path), ensure_ascii=False, separators=(",", ":"))
    data = data.replace("<", "\\u003c")
    faces = [
        ("Atlas Inter", 400, "Inter-Regular"),
        ("Atlas Inter", 700, "Inter-Bold"),
        ("Atlas Garamond", 700, "CormorantGaramond-Bold"),
    ]
    fonts = []
    for family, weight, name in faces:
        code = b64encode((ROOT / "fonts" / (name + ".woff")).read_bytes()).decode("ascii")
        fonts.append(f"@font-face{{font-family:'{family}';font-weight:{weight};"
                     f"src:url(data:font/woff;base64,{code}) format('woff');font-display:swap;}}")
    replacements = {
        "/* FONTS */": "\n".join(fonts),
        "/* STYLES */": (ROOT / "src/presentation.css").read_text(encoding="utf-8"),
        "/* SCRIPT */": (ROOT / "src/presentation.js").read_text(encoding="utf-8"),
        "TRACE_JSON": data,
    }
    html = (ROOT / "src/index.html").read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        html = html.replace(placeholder, value, 1)
    Path(output).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python build.py TRACE_ARCHIVE.zip OUTPUT.html")
    build(*sys.argv[1:])
