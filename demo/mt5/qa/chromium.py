"""Optional offline browser verification and screenshot capture using Playwright."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

SCENES = ("Read", "Encode", "Challenge", "Contrast", "Defend", "Decide", "Reveal")
JS = Path(__file__).with_name("replay_checks.js")


def run(browser, html, output):
    results = []
    for width, height in ((1366, 768), (1920, 1080)):
        for case, frames in ((1, 37), (0, 40)):
            context = browser.new_context(offline=True, viewport={"width": width, "height": height})
            page = context.new_page()
            errors, requests = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("request", lambda req: requests.append(req.url) if req.url.startswith(("https:", "http:")) else None)
            page.goto(html.as_uri())
            page.add_script_tag(content=JS.read_text(encoding="utf-8"))
            page.evaluate("document.fonts.ready.then(() => true)")
            page.evaluate("qa.runControls()")
            page.evaluate("caseIndex => { qa.set('#case',caseIndex); qa.set('#speed','1'); qa.click('#play'); qa.advanceBy(0); }", str(case))
            folder = output / f"{width}-case{case+1}"
            folder.mkdir(parents=True, exist_ok=True)
            elapsed = 0
            start = 0
            durations = (3200, 2800, 3000, 3500, 4200, frames * 340, 2300)
            for number, (name, duration) in enumerate(zip(SCENES, durations), 1):
                observations = set()
                for sample, phase in enumerate((.23, .55, .86, .99985), 1):
                    target = start + duration * phase
                    if number == 7 and sample == 4:
                        target = start + duration + 1
                    page.evaluate("t => qa.byFrame(t)", target - elapsed)
                    elapsed = target
                    state = page.evaluate("qa.state()")
                    assert state["stage"] == name, (name, state)
                    assert state["loops"] == (0 if number == 7 and sample == 4 else 1), state
                    layout = page.evaluate("qa.layout()")
                    assert layout["docWidth"] == width and layout["canvasWidth"] == layout["canvasClient"], (name, layout)
                    assert layout["footerBottom"] <= height, (name, layout)
                    if sample == 4:
                        page.evaluate("qa.verifyEndpoints()")
                    observations.add(page.evaluate("qa.semantics()"))
                    page.screenshot(path=folder / f"{number:02}-{name}-{sample}.png")
                assert len(observations) >= 3, name
                start += duration
            page.evaluate("""() => {
              const snapshot = qa.semantics();
              qa.byFrame(4000);
              if (qa.semantics() !== snapshot) throw Error('End screen moved');
            }""")
            assert page.evaluate("qa.state().global") == 100
            assert not requests and not errors and not page.evaluate("qa.errors"), (requests, errors)
            results.append({"viewport": [width, height], "case": case + 1, "scenes": len(SCENES), "status": "PASS"})
            context.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("html", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", help="Optional path to Chromium or Chrome")
    args = parser.parse_args()
    with sync_playwright() as tool:
        browser = tool.chromium.launch(executable_path=args.executable)
        result = run(browser, args.html.resolve(), args.output)
        report = {"engine": f"Chromium {browser.version}", "runs": result}
        (args.output / "chromium-results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
