/* Run after loading the standalone HTML. Only the RAF clock is controlled. */
const qa = (() => {
  const host = selector => document.querySelector(selector);
  const set = (selector, value) => {
    host(selector).value = value;
    host(selector).dispatchEvent(new Event("change", {bubbles:true}));
  };
  const click = selector => host(selector).click();
  const errors = [];
  window.addEventListener("error", event => errors.push(event.message));
  window.addEventListener("unhandledrejection", event => errors.push(String(event.reason)));
  let now = performance.now();
  let nextId = 0;
  const pending = new Map();
  window.requestAnimationFrame = callback => {
    pending.set(++nextId, callback);
    return nextId;
  };
  window.cancelAnimationFrame = id => pending.delete(id);
  const advanceBy = millis => {
    now += millis;
    const work = [...pending.values()];
    pending.clear();
    work.forEach(callback => callback(now));
  };
  const byFrame = millis => {
    for (let left = millis; left > 0; left -= 16) advanceBy(Math.min(16, left));
  };
  const state = () => ({
    stage: host("#canvas").dataset.scene,
    p: Number(host("#canvas").dataset.progress),
    global: Number(host("#replayProgress").getAttribute("aria-valuenow")),
    play: host("#play").textContent,
    loops: pending.size
  });
  const target = () => host("#canvas>.scene");
  const semantics = () => [
    target().innerHTML,
    ...[...target().querySelectorAll("canvas")].map(canvas => canvas.toDataURL()),
    ...[...target().querySelectorAll(".article,.toklist")].map(el => el.scrollTop)
  ].join("|");
  const layout = () => ({
    width: innerWidth, height: innerHeight,
    docWidth: document.documentElement.scrollWidth,
    canvasWidth: host("#canvas").scrollWidth,
    canvasClient: host("#canvas").clientWidth,
    footerBottom: host(".footer").getBoundingClientRect().bottom,
    documentHeight: document.documentElement.scrollHeight,
    tokenRowHeight: host(".toklist span")?.offsetHeight ?? null
  });
  const assert = (condition, message) => {
    if (!condition) throw Error(message);
  };

  function runControls() {
    const results=[];
    set("#case", "1");
    set("#speed", "1");
    click("#play");
    byFrame(810);
    const read = state();
    assert(read.stage === "Read" && read.p > .23 && read.loops === 1, "Start");
    click("#play");
    const paused = semantics();
    byFrame(3600);
    assert(state().p === read.p && state().loops === 0 && semantics() === paused, "Pause freezes data and time");
    click("#play");
    byFrame(810);
    assert(state().p > .48 && state().p < .52, "Resume uses saved time");
    results.push("pause/resume preserves scene, progress, visual data and one pending callback");

    for (const rate of [.5, 1, 1.5, 2]) {
      click("#reset");
      set("#speed", String(rate));
      click("#play");
      advanceBy(0);
      byFrame(1000);
      assert(Math.abs(state().p - 1000 * rate / 3200) < .0002, "Speed " + rate);
    }
    set("#speed", "0.5");
    const before = state().p;
    byFrame(320);
    assert(Math.abs(state().p - before - .05) < .0002, "Speed change in flight");
    results.push("all four speeds and in-flight speed change retain timing");

    for (let i = 0; i < 5; i++) {
      click("#reset");
      assert(state().loops === 0 && state().p === 0 && state().stage === "Read", "Restart " + i);
      click("#play");
      byFrame(400);
      assert(state().loops === 1, "One loop after restart " + i);
    }
    set("#case","0");
    byFrame(10000);
    assert(state().stage === "Read" && state().p === 0 && state().loops === 0, "Case reset");
    assert(host("#foot").textContent.includes("case_01"), "Case identity");
    click("#inspect0");
    assert(host("#readInspector").open && host("#inspectText").textContent.length > 100, "Trace input inspector");
    host("#readInspector").close();
    click("#next");
    assert(state().stage === "Encode", "Next");
    set("#enc","IS4a");
    set("#attHead","cross3");
    assert(state().stage === "Encode" && state().loops === 0, "Inspect alternate attention slice");
    click("#prev");
    assert(state().stage === "Read", "Previous");
    click('[data-stage="5"]');
    set("#method","Baseline");
    click("#forwardstep");
    assert(host("#step").value === "1" && state().loops === 0, "Beam step and method");
    host(".beam-node").dispatchEvent(new MouseEvent("click", {bubbles:true}));
    assert(host("#beamInspect").textContent.includes("t=2"), "Trace candidate inspector");
    click("#results");
    assert(host("#resultsDialog").open, "Final-test evidence dialog opens");
    const evidence = host("#resultsDialog").textContent;
    for (const term of ["IS0", "IS1b", "28,1312", "27,7567", "27,8627", "Factuality chưa được đánh giá", "không phải metric của 12 replay runs"]) {
      assert(evidence.includes(term), "Evidence disclosure: " + term);
    }
    host("#resultsDialog").close();
    click("#about");
    const about = host("#dialog").textContent;
    assert(host("#dialog").open && about.includes("recorded inference") && about.includes("không phải live inference"), "Replay scope disclosure");
    assert(about.includes("IS4a") && about.includes("IS1b") && about.includes("CAD không được sử dụng"), "Historical/final configuration distinction");
    host("#dialog").close();
    click("#reset");
    assert(state().stage === "Read" && state().loops === 0, "Full restart");
    results.push("restart, case switch, stage navigation, attention controls, beam inspection and final-evidence disclosures");
    return results;
  }

  function verifyEndpoints() {
    const data = JSON.parse(host("#trace-data").textContent);
    const d = data.cases[Number(host("#case").value)];
    const measured = d.focus_beam.candidates.find(c => c.token_id === d.focus.token);
    const f = measured.fused_logprob === null ? 0 : 100 * Math.exp(measured.fused_logprob);
    if (state().stage === "Encode") {
      const e = d.encoder.IS0;
      const tests = [
        ["emb", e.embedding_slice, false],
        ["hidden", e.hidden_slice, false],
        ["att", e.attention_slices[0].values, true]
      ];
      for (const [id, values, attention] of tests) {
        const canvas = host("#" + id);
        assert(canvas.height === values.length && canvas.width === values[0].length, id + " shape");
        const max = Math.max(...values.flat().map(Math.abs),1e-12);
        for (const [x,y] of [[0,0],[3,7],[12,20]]) {
          const val = values[y][x];
          const intensity = attention ? Math.sqrt(val / max) : Math.abs(val) / max;
          const ink = attention ? [36,106,86] : val < 0 ? [139,25,17] : [0,50,75];
          const rgb = [251,249,245].map((base,i) => Math.round(base + (ink[i]-base)*intensity));
          const actual = Array.from(canvas.getContext("2d").getImageData(x,y,1,1).data).slice(0,3);
          assert(actual.every((v,i) => v === rgb[i]), id + " pixel at " + x + "," + y);
        }
      }
    }
    if (state().stage === "Challenge") {
      for (const kind of ["context","no_context"]) {
        const row = host(`[data-branch="${kind}"] .focus`);
        assert(row.querySelector(".branch-logit").textContent === measured[kind + "_logit"].toFixed(3), kind + " logit");
        const expected = 100 * Math.exp(measured[kind + "_logprob"]);
        const actual = parseFloat(row.querySelector("output").textContent);
        assert(Math.abs(expected - actual) <= Math.max(.0051, expected * .005), kind + " probability");
      }
    }
    if (["Read","Encode"].includes(state().stage)) {
      assert(layout().tokenRowHeight >= 22, "Visible token rows");
    }
    if (state().stage === "Read") {
      assert(Number(host("#budgetCount0").textContent) === d.encoder.IS0.input_ids.length, "Native budget");
      assert(Number(host("#budgetCount1").textContent) === d.encoder.IS4a.input_ids.length, "Selector budget");
    }
    if (state().stage === "Contrast") {
      const first = [...document.querySelectorAll(".rank-row")].find(row => row.querySelector(".rank-value").textContent === "1");
      assert(Number(first.dataset.token) === d.focus.token, "Fused rank");
      assert(Math.abs(parseFloat(first.querySelector("output").textContent) - f) < .0051, "Fused probability");
    }
    if (state().stage === "Defend") {
      for (const id of ["gateLegalLabel","gatePlausibleLabel"]) {
        const text = host("#" + id + " text").getBBox();
        const tag = host("#" + id + " rect").getBBox();
        assert(text.x + text.width <= tag.x + tag.width - 3, id + " fits label");
      }
      const outputs = [...document.querySelectorAll(".defend-chart tr.focus output")];
      assert(Math.abs(parseFloat(outputs[0].textContent) - f) < .0051, "Pre-mask endpoint");
      assert(outputs[1].textContent === "0%", "Post-mask endpoint");
    }
    if (state().stage === "Decide") {
      const run = d.runs[host("#method").value];
      const frame = run.frames.at(-1);
      const shown=[...document.querySelectorAll("#beam .beam-node .mono")].map(el=>el.textContent);
      assert(JSON.stringify(shown) === JSON.stringify(frame.expansions.map(x=>x.status + " · " + x.total.toFixed(3))), "Beam endpoint scores");
    }
    if (state().stage === "Reveal") {
      const titles=[...document.querySelectorAll(".head")].map(el=>el.textContent);
      const outcomes=Object.values(d.runs);
      assert(JSON.stringify(titles) === JSON.stringify(outcomes.map(run=>run.prediction)), "Exact predictions");
      const metrics=[...document.querySelectorAll(".reveal-metric output")].map(el=>el.textContent);
      assert(JSON.stringify(metrics) === JSON.stringify(outcomes.flatMap(run=>[
        String(run.result.token_ids.length-1), run.result.sequence_score.toFixed(3)
      ])), "Mounted counts and scores");
    }
  }

  return {set, click, advanceBy, byFrame, state, semantics, layout, runControls, verifyEndpoints, errors};
})();
