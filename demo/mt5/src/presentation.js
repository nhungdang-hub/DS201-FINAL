"use strict";

const DATA = JSON.parse(document.getElementById("trace-data").textContent);
const CHECKPOINT = DATA.checkpoint;
const STAGES = [
  ["Read", "Văn bản nguồn & dòng token trích xuất", "Theo dõi hai cách đưa văn bản vào encoder.", 3200],
  ["Encode", "Giải phẫu tensor & mạng encoder", "Các lát tensor thực nghiệm của checkpoint I29.", 2800],
  ["Challenge", "Hai nhánh suy luận trên cùng trọng số", "Cùng decoder prefix, khác đầu vào encoder.", 3000],
  ["Contrast", "Phép biến đổi đối chứng vector logit", "So sánh hai phân phối tại cùng một prefix.", 3500],
  ["Defend", "Buồng lọc hai tầng & ngưỡng hợp lý", "Legal mask → plausibility → softmax.", 4200],
  ["Decide", "Cây tìm kiếm chùm & tiến hóa giả thuyết", "Theo dõi mở rộng nhánh ở từng bước sinh.", 0],
  ["Reveal", "Kết quả thực nghiệm & tiêu đề được sinh", "Đối chiếu sáu cấu hình giải mã.", 2300]
];

const GUARD = "Guarded stress CAD";
const FRAME_MS = 340;
const state = {
  caseIndex: 1, stage: 0, elapsed: 0, rate: 1, playing: false,
  complete: false, raf: null, last: null, method: GUARD, encoder: "IS0", attention: "0"
};

const $ = id => document.getElementById(id);
const all = (selector, parent = document) => Array.from(parent.querySelectorAll(selector));
const clamp = (n, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, n));
const phase = (p, start, end) => clamp((p - start) / (end - start));
const smooth = p => p * p * (3 - 2 * p);
const mix = (start, end, p) => start + (end - start) * p;
const opacity = (el, p) => { el.style.opacity = p.toFixed(3); };
const width = (el, p) => { el.style.width = `${(100 * p).toFixed(3)}%`; };
const esc = value => String(value ?? "").replace(/[&<>"']/g, ch => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[ch]));
const currentCase = () => DATA.cases[state.caseIndex];
const currentRun = () => currentCase().runs[state.method];
const label = id => id === 0 ? "⟨start⟩" : id === 1 ? "⟨EOS⟩"
  : (currentCase().token_labels[id] ?? `[${id}]`).replace(/▁/g, "·");
const decodePrefix = ids => ids.slice(1).map(id => id === 1 ? " ⟨EOS⟩"
  : (currentCase().token_labels[id] ?? `[${id}]`).replace(/▁/g, " ")).join("").trim() || "⟨start⟩";
const prob = lp => lp === null ? 0 : 100 * Math.exp(lp);
const formatProb = x => x === 0 ? "0%" : x < .01 ? `${x.toExponential(2)}%` : `${x.toFixed(x < .1 ? 4 : 2)}%`;
const fmt = n => n === null ? "−∞" : n.toFixed(3);
const duration = index => index === 5 ? currentRun().frames.length * FRAME_MS : STAGES[index][3];
const svgBox = (x,y,w,h,cls) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" class="svg-box ${cls}"/>`;
const textAt = (x,y,body,cls="") => `<text x="${x}" y="${y}" class="${cls}">${esc(body)}</text>`;
const wire = (id, path, cls="") => `<path id="${id}" d="${path}" class="wire ${cls}"/>`;
const packet = (id, fill) => `<circle id="${id}" class="packet" r="4" fill="${fill}" opacity="0"/>`;
const bar = (color="") => `<div class="bar ${color}"><i></i></div>`;
const probabilityCell = (color="") => `<div class="probcell">${bar(color)}<output>—</output></div>`;
const tokenTag = id => `<span class="tag" title="Token ID ${id}">${esc(label(id))}</span>`;
const scene = html => { $("canvas").innerHTML = `<div class="scene">${html}</div>`; };
const on = (id, handler) => { $(id).onclick = handler; };

const integer = n => n.toLocaleString("vi-VN");
const figure = (number, name, detail = "") => `<div class="figure-heading">
  <span>FIG ${number} — ${esc(name)}</span><span>${esc(detail)}</span></div>`;
const ribbon = (id, path, color) => `<path id="${id}" d="${path}" class="ribbon ${color}"/>`;
function tokenList(encoder, id) {
  return `<div class="toklist" id="${id}">${encoder.shown_positions.map(i =>
    `<span title="Vị trí ${i} · ID ${encoder.input_ids[i]}"><b>${String(i).padStart(2,"0")}</b> ${esc(label(encoder.input_ids[i]))}</span>`).join("")}</div>`;
}
function highlightTokens(list, tokens, shown) {
  if (list.dataset.shown === String(shown)) return;
  list.dataset.shown = shown;
  const index = clamp(shown - 1, 0, tokens.length - 1);
  tokens.forEach((token, i) => {
    token.classList.toggle("seen", i < shown);
    token.classList.toggle("current", i === index && shown > 0);
  });
  list.scrollTop = Math.max(0, tokens[index].offsetTop - tokens[0].offsetTop - list.clientHeight * .40);
}
function slab(id, title, values) {
  return `<div class="tensor-slab">
    <div class="plate-label">${esc(title)}<span>${values.length}×${values[0].length}</span></div>
    <div class="matrix-wrap"><canvas id="${id}" aria-label="${esc(title)}"></canvas><span class="tooltip"></span></div>
  </div>`;
}

function route(pathId, markerId) {
  const path = $(pathId);
  const marker = $(markerId);
  const length = path.getTotalLength();
  return (p, show = 1) => {
    const point = path.getPointAtLength(length * clamp(p));
    marker.setAttribute("transform", `translate(${point.x} ${point.y})`);
    opacity(marker, show);
  };
}

function focusData(d) {
  const beam = d.focus_beam;
  const run = d.runs[GUARD];
  const candidate = beam.candidates.find(item => item.token_id === d.focus.token);
  const frame = run.frames[d.focus.step - 1];
  return { beam, run, candidate, frame };
}

function candidateRows(beam, ids) {
  const byId = new Map(beam.candidates.map(item => [item.token_id, item]));
  return Array.from(new Set(ids), id => byId.get(id));
}

function paintCell(cell, value, amount, available) {
  width(cell.querySelector("i"), clamp(value / 100) * amount);
  cell.querySelector("output").textContent = available ? formatProb(value) : "—";
}

function mountRead(d) {
  const selection = d.input_selection;
  const picked = new Set(selection.info.selected_sentence_indices);
  const keeps = i => !selection.info.selection_applied || picked.has(i);
  const encoder = d.encoder.IS0;
  const routes = [
    ["IS0 · Native truncation", encoder,
      selection.info.baseline_truncated ? "Cắt bên phải" : "Giữ toàn văn"],
    ["IS4a · Salience selection", d.encoder.IS4a,
      selection.info.selection_applied ? `Giữ ${picked.size}/${selection.sentences.length} câu` : "Bypass · giữ toàn văn"]
  ];
  scene(`
    ${figure("1.1", "Văn bản có chú giải → subword → tensor đầu vào", "IS0 · " + d.case_id)}
    <div class="read-plate">
      <svg class="ribbons read-ribbons" viewBox="0 0 1000 300" preserveAspectRatio="none" aria-hidden="true">
        ${ribbon("articleWire","M350 142 C425 142 449 89 544 89","context")}
        ${ribbon("salienceWire","M350 211 C435 211 450 186 555 186","guarded")}
        ${ribbon("nativeWire","M625 116 C690 116 720 144 820 144","context")}
        ${packet("readPacket","var(--blue)")}${packet("saliencePacket","var(--green)")}${packet("nativePacket","var(--blue)")}
      </svg>
      <article class="document">
        <div class="plate-label"><span>Bài báo gốc · ${esc(d.source)}</span><span>${integer(d.source_tokens)} token nguồn</span></div>
        <div class="document-body">
          <div class="article-meter"><div class="budget"><i id="readMeter"></i></div><span id="readCount"></span></div>
          <div class="article" id="article">${selection.sentences.map((sentence, i) =>
            `<p class="${keeps(i) ? "kept" : "omit"}"><span class="sentence-no">${String(i + 1).padStart(2, "0")}</span><span class="sentence-text">${esc(sentence)}</span></p>`).join("")}</div>
          <div class="budgets">${routes.map(([title, enc, note], i) => `
            <div class="read-route">
              <button class="route-name" id="inspect${i}" title="Xem văn bản đầu vào">${title} ↗</button>
              <div class="budget-amount"><strong id="budgetCount${i}">0</strong> / ${CHECKPOINT.max_input_tokens}</div>
              <div class="budget ${i ? "green" : ""}"><i id="budgetFill${i}"></i></div>
              <span>${note} · encoder nhận ${enc.input_ids.length}</span>
            </div>`).join("")}
          </div>
        </div>
      </article>
      <div class="read-tokens">
        <div class="plate-label">Token stream · IS0</div>
        ${tokenList(encoder, "readTokens")}
      </div>
      <div class="read-tensor">
        ${slab("readEmb", "Embedding entry", encoder.embedding_slice)}
        <div class="tensor-note">Token ID → vector<br><span>${CHECKPOINT.tokenizer_length.toLocaleString("vi-VN")} mục tokenizer</span></div>
      </div>
    </div>
    <div class="notation"><i class="key green"></i>IS4a là nhánh trong trace validation lịch sử, không phải cấu hình final test. Final test dùng IS0 chính và IS1b ablation. <span>·</span> Lát IS0 dùng trong các cảnh CAD.</div>
    <dialog class="dialog" id="readInspector"><form method="dialog"><button>Đóng</button></form>
      <h3 id="inspectTitle"></h3><div id="inspectText" class="inspect-text"></div>
    </dialog>
  `);
  const lines = all("#article p");
  const article = $("article");
  const list = $("readTokens");
  const tokens = all("span", list);
  const embed = setupMatrix($("readEmb"), encoder.embedding_slice, false);
  const routesUI = routes.map(([title, enc], i) => {
    on("inspect" + i, () => {
      pause();
      $("inspectTitle").textContent = title + " · " + enc.input_ids.length + " token";
      $("inspectText").textContent = enc.effective_text;
      $("readInspector").showModal();
    });
    return { count: $("budgetCount" + i), fill: $("budgetFill" + i), n: enc.input_ids.length };
  });
  const articleFlow = route("articleWire", "readPacket");
  const salience = route("salienceWire", "saliencePacket");
  const native = route("nativeWire", "nativePacket");
  let lastLine = -1;
  return p => {
    const reading = phase(p, 0, .975);
    const finished = reading === 1;
    const exact = reading * lines.length;
    const index = Math.min(lines.length - 1, Math.floor(exact));
    const local = exact - index;
    const marker = finished ? -2 : index;
    if (marker !== lastLine) {
      lines.forEach((line, i) => {
        line.classList.toggle("is-read", i < index || finished);
        line.classList.toggle("is-reading", i === index && !finished);
      });
      const visibleLine = finished ? (selection.info.selected_sentence_indices.at(-1) ?? 0) : index;
      article.scrollTop = Math.max(0, lines[visibleLine].offsetTop - lines[0].offsetTop - article.clientHeight * .30);
      lastLine = marker;
    }
    width($("readMeter"), reading);
    $("readCount").textContent = `${index + 1}/${lines.length} câu`;
    articleFlow(phase(local, 0, .80), Number(!finished));
    salience(phase(local, .22, 1), Number(!finished && local > .2 && keeps(index)));
    native(phase(local, .36, 1), Number(!finished && local > .36));
    const retained = lines.reduce((mass, _, i) => mass + (keeps(i) ? clamp(exact - i) : 0), 0);
    const selected = selection.info.selection_applied ? retained / picked.size : reading;
    const counts = [Math.min(routesUI[0].n, Math.floor(reading * d.source_tokens + 1e-7)),
      Math.floor(selected * routesUI[1].n + 1e-7)];
    routesUI.forEach(({count, fill}, i) => {
      count.textContent = counts[i];
      width(fill, counts[i] / CHECKPOINT.max_input_tokens);
    });
    const shown = phase(p, .21, .97);
    highlightTokens(list, tokens, Math.floor(shown * tokens.length));
    embed(shown);
  };
}

function setupMatrix(canvas, values, isAttention) {
  const rows = values.length;
  const cols = values[0].length;
  const context = canvas.getContext("2d");
  const image = document.createElement("canvas");
  canvas.width = image.width = cols;
  canvas.height = image.height = rows;
  const source = image.getContext("2d");
  const max = Math.max(...values.flat().map(Math.abs), 1e-12);
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const value = values[y][x];
      const intensity = isAttention ? Math.sqrt(clamp(value / max)) : Math.abs(value) / max;
      const color = isAttention ? [36,106,86] : value < 0 ? [139,25,17] : [0,50,75];
      source.fillStyle = `rgb(${color.map((c, i) => Math.round([251,249,245][i] + (c - [251,249,245][i]) * intensity)).join(",")})`;
      source.fillRect(x, y, 1, 1);
    }
  }
  let visibleRows = -1;
  canvas.addEventListener("pointermove", event => {
    const rect = canvas.getBoundingClientRect();
    const x = clamp(Math.floor((event.clientX - rect.left) * cols / rect.width), 0, cols - 1);
    const localX = clamp(event.clientX - rect.left, 0, rect.width);
    const tilt = Math.tan(Math.PI / 20);
    const localY = event.clientY - rect.top - (rect.width - localX) * tilt;
    const y = clamp(Math.floor(localY * rows / (rect.height - rect.width * tilt)), 0, rows - 1);
    canvas.nextElementSibling.textContent = y < visibleRows
      ? `row ${y} · col ${x} · ${values[y][x].toPrecision(7)}` : "";
  });
  return fraction => {
    const shown = Math.floor(rows * fraction + 1e-7);
    if (shown === visibleRows) return;
    visibleRows = shown;
    context.fillStyle = "#EFEEEA";
    context.fillRect(0, 0, cols, rows);
    if (shown) context.drawImage(image, 0, 0, cols, shown, 0, 0, cols, shown);
  };
}

function mountEncode(d) {
  const encoder = d.encoder[state.encoder];
  const self = !state.attention.startsWith("cross");
  const last = encoder.attention_slices.at(-2);
  const slice = self ? encoder.attention_slices[Number(state.attention)]
    : d.cross_attention[Number(state.attention.slice(5))];
  scene(`
    ${figure("2.1", "Giải phẫu không gian encoder · lược đồ các lớp", "Đỏ − · Lam + · Lục attention")}
    <div class="beamtoolbar encode-controls">
      <label for="enc">Encoder</label><select id="enc"><option>IS0</option><option>IS4a</option></select>
      <label for="attHead">Attention</label>
      <select id="attHead">${[...encoder.attention_slices, ...d.cross_attention].map((a, i) =>
        `<option value="${i < 4 ? i : "cross" + (i - 4)}">${i < 4 ? "Encoder self" : "Decoder cross · IS0"} · L${a.layer + 1} / H${a.head + 1}</option>`).join("")}</select>
      <span class="phase callout" id="encodePhase"></span>
    </div>
    <div class="encode-plate">
      <svg class="ribbons" viewBox="0 0 1000 300" preserveAspectRatio="none" aria-hidden="true">
        ${ribbon("encodeIn","M81 126 C135 126 154 155 230 155","context")}
        ${ribbon("encodeMid","M295 155 C350 155 362 173 456 173","context")}
        ${ribbon("encodeOut","M537 173 C578 173 615 147 689 147","guarded")}
        ${ribbon("encodeAttention","M728 147 C779 147 814 125 892 125","guarded")}
        <g id="encodePacket" class="packet"><rect x="-24" y="-10" width="48" height="20" class="context-box"/><text id="encodePacketText" text-anchor="middle" y="4"></text></g>
        ${packet("layerPacket","var(--blue)")}${packet("hiddenPacket","var(--green)")}${packet("attentionPacket","var(--green)")}
      </svg>
      <div class="encode-tokens">
        <div class="plate-label">Input slice · 0–${encoder.shown_positions.at(-1)}</div>
        ${tokenList(encoder, "tokenSlice")}
      </div>
      ${slab("emb", "Embedding", encoder.embedding_slice)}
      <div class="encoder-anatomy">
        <div class="plate-label">Encoder stack · L1–L${last.layer + 1}</div>
        <div class="layer-chain">${Array.from({length:last.layer + 1}, (_, i) => `<span style="--i:${i}"></span>`).join("")}
          <div class="layer-annotation" id="layerAnnotation"><strong>L1</strong><span>Self-attn · FFN</span><span>RMSNorm · RMS(x)</span></div>
        </div>
        <div class="tensor-note">Lớp encoder · sơ đồ</div>
      </div>
      ${slab("hidden", `Hidden cuối L${last.layer + 1}`, encoder.hidden_slice)}
      ${slab("att", `${self ? "Self" : "Cross"} attention · L${slice.layer + 1}/H${slice.head + 1}`, slice.values)}
    </div>
    <svg id="attentionLinks" class="track-svg" viewBox="0 0 760 68" role="img" aria-label="Liên kết attention theo trọng số đo được"></svg>
    <div class="notation">Hidden state lấy từ đầu ra cuối encoder. Đường nối dùng trọng số trong lát đo, không suy ra tác động nhân quả.</div>
  `);
  const emb = setupMatrix($("emb"), encoder.embedding_slice, false);
  const hidden = setupMatrix($("hidden"), encoder.hidden_slice, false);
  const att = setupMatrix($("att"), slice.values, true);

  const inFlow = route("encodeIn", "encodePacket");
  const midFlow = route("encodeMid", "layerPacket");
  const outFlow = route("encodeOut", "hiddenPacket");
  const attFlow = route("encodeAttention", "attentionPacket");
  const inputTokens = $("tokenSlice");
  const tokens = all("span", inputTokens);
  const layers = all(".layer-chain > span");
  const attentionGraph = $("attentionLinks");
  const encoderInput = self ? encoder.input_ids : d.encoder.IS0.input_ids;
  const queries = self ? encoder.input_ids : d.runs[GUARD].result.token_ids;
  $("enc").value = state.encoder;
  $("attHead").value = state.attention;
  $("enc").onchange = event => {
    pause();
    state.encoder = event.target.value;
    mount();
  };
  $("attHead").onchange = event => {
    pause();
    state.attention = event.target.value;
    mount();
  };

  let lastQuery = -2;
  let lastToken = -1;
  const showAttention = query => {
    if (lastQuery === query) return;
    lastQuery = query;
    if (query < 0) {
      attentionGraph.innerHTML = textAt(8, 36, "Liên kết token");
      return;
    }
    const row = slice.values[query];
    const top = row.map((weight, i) => ({weight, i}))
      .sort((a,b) => b.weight - a.weight).slice(0, 3);
    attentionGraph.innerHTML = textAt(5, 58, `q${query} · ${label(queries[query])}`, "mono")
      + top.map(({weight, i}, j) => {
        const x = 240 + j * 210;
        const path = `M30 40 C105 5 ${x - 90} 5 ${x} 40`;
        return `<path d="${path}" fill="none" stroke="var(--green)" stroke-width="${.7 + 4 * Math.sqrt(weight)}" opacity="${.35 + .65 * Math.sqrt(weight)}"><title>${weight.toPrecision(6)}</title></path>`
          + textAt(x - 20, 58, `${i} · ${label(encoderInput[i]).slice(0, 6)} · ${weight.toPrecision(3)}`, "mono");
      }).join("");
  };
  return p => {
    const embedding = phase(p, 0, .46);
    const network = phase(p, .20, .79);
    const attAmount = phase(p, .35, .99);
    const current = Math.min(tokens.length - 1, Math.floor(embedding * tokens.length));
    const layer = Math.min(last.layer, Math.floor(network * layers.length));
    emb(embedding);
    hidden(phase(p, .61, 1));
    att(attAmount);
    showAttention(Math.floor(slice.values.length * attAmount + 1e-7) - 1);
    if (current !== lastToken) {
      highlightTokens(inputTokens, tokens, current + 1);
      $("encodePacketText").textContent = label(encoder.input_ids[encoder.shown_positions[current]]).slice(0, 6);
      lastToken = current;
    }
    layers.forEach((node, i) => {
      node.classList.toggle("seen", network > 0 && i <= layer);
      node.classList.toggle("current", network > 0 && i === layer);
    });
    $("layerAnnotation").firstElementChild.textContent = "L" + (layer + 1);
    $("layerAnnotation").style.setProperty("--active-layer", layer);
    inFlow(embedding, Number(embedding < 1));
    midFlow(network, Number(network > 0 && network < 1));
    outFlow(phase(p, .61, 1), Number(p >= .61 && p < 1));
    attFlow(attAmount, Number(attAmount > 0 && attAmount < 1));
    $("encodePhase").textContent = p < .22 ? "Đưa token vào embedding"
      : p < .76 ? `Encoder layer ${layer + 1}/${layers.length}` : "Hidden state và attention đã đo";
  };
}

function mountChallenge(d) {
  const {beam, candidate, frame} = focusData(d);
  const branch = (name, distribution, color) => {
    const rows = candidateRows(beam, [candidate.token_id, ...beam.top_ids[distribution].slice(0, 4)]);
    return {name, rows, color, key: distribution, logits: distribution + "_logit", probs: distribution + "_logprob"};
  };
  const context = branch("Logits · context", "context", "context");
  const empty = branch("Logits · no-context", "no_context", "empty");
  scene(`
    ${figure("3.1", "Đối chứng theo ngữ cảnh · θ dùng chung", `STEP ${frame.step} / BEAM ${beam.beam_index + 1}`)}
    <div class="pathway-plate">
      <svg class="ribbons" viewBox="0 0 1000 320" preserveAspectRatio="none" aria-hidden="true">
        ${ribbon("splitContext","M170 76 C300 76 347 134 470 136","context")}
        ${ribbon("splitEmpty","M170 248 C300 248 347 187 470 185","empty")}
        ${ribbon("contextOutput","M540 136 C650 130 700 78 815 78","context")}
        ${ribbon("emptyOutput","M540 185 C650 193 700 245 815 245","empty")}
        ${wire("prefixContext","M500 14 C500 55 452 62 452 109","context")}
        ${wire("prefixEmpty","M500 14 C502 55 559 99 559 194","empty")}
        ${packet("prefixParticleC","var(--blue)")}${packet("prefixParticleU","var(--red)")}
        ${packet("splitParticleC","var(--blue)")}${packet("splitParticleU","var(--red)")}
        ${packet("contextParticle","var(--blue)")}${packet("emptyParticle","var(--red)")}
      </svg>
      <div class="pathway-inputs">
        <div class="branch-card context" id="branchContext">
          <div class="plate-label">A · Context</div>
          <div><strong>Văn bản IS0</strong><span>${integer(d.encoder.IS0.input_ids.length)} token IDs</span></div>
        </div>
        <div class="branch-card empty" id="branchEmpty">
          <div class="plate-label">B · No-context</div>
          <div><strong>Input rỗng → EOS</strong><span>${d.encoder.empty.input_ids.length} token ID · mask [${d.encoder.empty.attention_mask.join(", ")}]</span></div>
        </div>
      </div>
      <div class="shared-core">
        <div class="shared-prefix"><span>Decoder prefix dùng chung</span><strong>${esc(decodePrefix(beam.prefix_ids))}</strong></div>
        <div class="operator-slab">
          <div class="plate-label">Shared weights · θ</div>
          <div class="schematic-core">
            <b>mT5-small</b><span>Encoder → Decoder → LM head</span><span>Checkpoint I29 · schematic</span>
          </div>
          <div class="slab-bottom">${integer(CHECKPOINT.model_vocab_size)} logits / nhánh</div>
        </div>
        <div class="phase" id="syncState"></div>
      </div>
      <div class="pathway-outputs">
        ${[context,empty].map(({name,rows,color,key}) => `
          <div class="branch-card ${color}">
            <div class="plate-label">${name}</div>
            <table class="probtable branch-prob" data-branch="${key}">
              <thead><tr><th>Token</th><th>Logit</th><th>p(token)</th></tr></thead>
              <tbody>${rows.map(item => `<tr class="${item === candidate ? "focus" : ""}"><td>${tokenTag(item.token_id)}</td><td class="branch-logit">—</td><td>${probabilityCell(color)}</td></tr>`).join("")}</tbody>
            </table>
          </div>`).join("")}
      </div>
    </div>
    <div class="notation">Nhánh B vẫn chạy encoder–decoder với EOS hợp lệ. Xác suất từng nhánh là softmax của logits nhánh đó, trước fusion.</div>
  `);
  const routeC = route("splitContext", "splitParticleC");
  const routeU = route("splitEmpty", "splitParticleU");
  const prefixC = route("prefixContext", "prefixParticleC");
  const prefixU = route("prefixEmpty", "prefixParticleU");
  const outputC = route("contextOutput", "contextParticle");
  const outputU = route("emptyOutput", "emptyParticle");
  const groups = [context,empty].map(({key,rows,logits,probs}) =>
    all(`[data-branch="${key}"] tbody tr`).map((tr,i) => ({
      tr, logit: rows[i][logits], probability: prob(rows[i][probs]),
      value: tr.querySelector(".branch-logit"), cell: tr.querySelector(".probcell")
    })));
  return p => {
    const split = phase(p, .02, .30);
    const sync = phase(p, .17, .43);
    const out = phase(p, .37, .72);
    routeC(split, Number(split > 0 && split < 1));
    routeU(split, Number(split > 0 && split < 1));
    prefixC(sync, Number(sync > 0 && sync < 1));
    prefixU(sync, Number(sync > 0 && sync < 1));
    outputC(out, Number(out > 0 && out < 1));
    outputU(out, Number(out > 0 && out < 1));
    opacity($("branchContext"), .45 + .55 * split);
    opacity($("branchEmpty"), .45 + .55 * split);
    $("syncState").textContent = sync === 1
      ? `Prefix đồng bộ · ${beam.prefix_ids.length} IDs` : "Đồng bộ hai lượt forward";
    groups.forEach(group => group.forEach(({tr,logit,probability,value,cell},i) => {
      const reveal = smooth(phase(p, .34 + i * .066, .53 + i * .066));
      opacity(tr, .18 + .82 * reveal);
      value.textContent = reveal > .6 ? fmt(logit) : "—";
      paintCell(cell, probability, reveal, reveal > .6);
    }));
  };
}

function mountContrast(d) {
  const {beam, run, candidate, frame} = focusData(d);
  const rows = candidateRows(beam, [
    candidate.token_id, ...beam.top_ids.context.slice(0, 3), ...beam.top_ids.fused.slice(0, 3)
  ]);
  const sorted = value => rows.slice().sort((a,b) => (b[value] ?? -Infinity) - (a[value] ?? -Infinity));
  const contextOrder = sorted("context_logprob");
  const fusedOrder = sorted("fused_logprob");
  const alpha = run.settings.alpha;
  const vector = [candidate, ...contextOrder.filter(item => item !== candidate).slice(0, 3)];
  scene(`
    ${figure("4.1", "Phép chiếu vector đối chứng · từ logit đến xác suất", `V = ${integer(CHECKPOINT.model_vocab_size)} · α = ${alpha} · STEP ${frame.step}`)}
    <div class="contrast-plate">
      <svg class="ribbons" viewBox="0 0 1000 300" preserveAspectRatio="none" aria-hidden="true">
        ${ribbon("fuseContext","M170 75 C240 75 261 127 365 139","context")}
        ${ribbon("fuseEmpty","M170 228 C250 228 280 172 365 155","empty")}
        ${ribbon("fuseOutput","M470 147 C556 147 561 123 673 123","guarded")}
        ${packet("fusePacketC","var(--blue)")}${packet("fusePacketU","var(--red)")}${packet("fusePacketZ","var(--green)")}
      </svg>
      <div class="contrast-inputs">
        ${[["context",1+alpha,"z_c · Context","context_logit"],["empty",-alpha,"z_u · No-context","no_context_logit"]].map(([color,factor,name,key]) =>
          `<div class="vector-card ${color}">
            <div class="plate-label">${name}<span>× ${factor}</span></div>
            <div class="vector-values">${vector.map(item => `<div>${tokenTag(item.token_id)}<span>${fmt(item[key])}</span><span>→ ${fmt(factor * item[key])}</span></div>`).join("")}</div>
          </div>`).join("")}
      </div>
      <div class="contrast-core">
        <div class="operator-slab">
          <div class="plate-label">Contrastive operator</div>
          <div class="equation"><span id="cadZ">z<sub>fused</sub> =</span> <span id="ctxTerm">(1 + α)z<sub>c</sub></span> <span id="unTerm">− αz<sub>u</sub></span></div>
          <div class="operator-out" id="fusedValue">${tokenTag(candidate.token_id)} <span>z<sub>fused</sub> = ${fmt(candidate.fused_logit)}</span></div>
          <div class="slab-bottom">Softmax trên ${integer(CHECKPOINT.model_vocab_size)} logits</div>
        </div>
        <div class="focusstat">
          ${tokenTag(candidate.token_id)}
          <strong>${formatProb(prob(candidate.context_logprob))}</strong><span>→</span>
          <strong id="focusFused">${formatProb(prob(candidate.fused_logprob))}</strong>
        </div>
      </div>
      <div class="rank-plate">
        <div class="plate-label">Chuyển dịch phân phối</div>
        <div class="rank-heading"><span>Hạng trong lát hiển thị</span><strong id="rankDistribution"></strong></div>
        <div class="rank-list" style="height:calc(${rows.length} * var(--row))">${rows.map(item => `
          <div class="rank-row ${item === candidate ? "strong" : ""}" data-token="${item.token_id}">
            <span class="rank-value"></span><span class="rank-token">${tokenTag(item.token_id)}</span>${bar("fused")}<output>—</output>
          </div>`).join("")}
        </div>
      </div>
    </div>
    <div class="notation">Chỉ ghi số đo ở hai đầu Context và Fused. Thanh trung gian thể hiện chuyển động nội suy; xác suất cao sau fusion chưa cho biết token vượt guard.</div>
  `);
  const ctx = route("fuseContext", "fusePacketC");
  const empty = route("fuseEmpty", "fusePacketU");
  const result = route("fuseOutput", "fusePacketZ");
  const items = all(".rank-row").map((el, i) => {
    const row = rows[i];
    return {
      el, fill: el.querySelector("i"), output: el.querySelector("output"),
      rank: el.querySelector(".rank-value"), start: contextOrder.indexOf(row), end: fusedOrder.indexOf(row),
      before: prob(row.context_logprob), after: prob(row.fused_logprob)
    };
  });
  return p => {
    const inProgress = phase(p, .06, .48);
    const outProgress = phase(p, .44, .65);
    const change = smooth(phase(p, .40, .88));
    ctx(inProgress, Number(inProgress > 0 && inProgress < 1));
    empty(inProgress, Number(inProgress > 0 && inProgress < 1));
    result(outProgress, Number(outProgress > 0 && outProgress < 1));
    opacity($("ctxTerm"), .2 + .8 * phase(p, 0, .21));
    opacity($("unTerm"), .2 + .8 * phase(p, .08, .31));
    opacity($("cadZ"), .35 + .65 * outProgress);
    opacity($("fusedValue"), outProgress);
    opacity($("focusFused"), phase(p, .67, .92));
    $("rankDistribution").textContent = change === 0 ? "Context" : change === 1 ? "Sau fusion" : "Chuyển động hiển thị";
    items.forEach(({el, fill, output, rank, start, end, before, after}) => {
      el.style.top = `calc(var(--row) * ${mix(start, end, change)})`;
      width(fill, mix(before, after, change) / 100);
      output.textContent = change === 0 ? formatProb(before) : change === 1 ? formatProb(after) : "—";
      rank.textContent = change === 0 ? start + 1 : change === 1 ? end + 1 : "·";
    });
  };
}

function mountDefend(d) {
  const {beam, run, candidate, frame} = focusData(d);
  const rows = candidateRows(beam, [...beam.top_ids.guarded.slice(0, 3), candidate.token_id,
    ...beam.top_ids.fused.slice(1, 3)]);
  const peak = beam.candidates.find(item => item.token_id === beam.top_ids.context[0]).context_logit;
  const margin = candidate.context_logit - peak;
  const beta = run.settings.plausibility_beta;
  const cutoff = Math.log(beta);
  const reason = !candidate.legal ? "Bị loại bởi legal mask"
    : !candidate.plausible ? "Hợp lệ về từ vựng · dưới ngưỡng plausibility" : "Vượt qua cả hai bộ lọc";
  const startX = 206, legalX = 414, plausibleX = 676, exitX = 914;
  const fields = rows.map((item, i) => {
    const y = 61 + 28 * i;
    const stop = item.legal ? plausibleX : legalX;
    const survives = item.kept;
    const tinted = survives ? "guarded" : "blocked";
    const out = survives ? `M${plausibleX} ${y} H${exitX}` : `M${stop} ${y} Q${stop+25} ${y} ${stop+44} ${y+17}`;
    const name = label(item.token_id);
    return `
      ${svgBox(10,y-11,196,22,tinted+"-box")}
      ${textAt(20,y+4,`${name}  ·  ${formatProb(prob(item.fused_logprob))}`,"mono " + tinted)}
      ${wire("guardIn"+i,`M${startX} ${y} H${legalX}`,tinted)}
      ${item.legal ? wire("guardLegal"+i,`M${legalX} ${y} H${plausibleX}`,tinted)
        : `<path id="guardLegal${i}" d="M${legalX} ${y} h1" fill="none" stroke="none"/>`}
      ${wire("guardOut"+i,out,tinted)}
      ${survives ? `<g id="guardEnd${i}">${svgBox(exitX,y-11,231,22,"guarded-box")}
        ${textAt(exitX+11,y+4,`${name}  →  ${formatProb(prob(item.guarded_logprob))}`,"mono guarded")}</g>`
        : `<g id="guardEnd${i}">${textAt(stop+48,y+21,`× ${name}`,"mono blocked")}</g>`}
      <g id="guardChip${i}" class="packet" opacity="0">${svgBox(-27,-10,54,20,tinted+"-box")}${textAt(-19,4,name.slice(0,7),"mono")}</g>`;
  }).join("");
  scene(`
    ${figure("5.1", "Hai mặt lọc trong không gian ứng viên",
      `α = ${run.settings.alpha} · β = ${beta} · STEP ${frame.step} / BEAM ${beam.beam_index + 1}`)}
    <svg class="track-svg defend-flow" viewBox="0 0 1156 239" role="img" aria-label="Quỹ đạo ứng viên qua hai mặt lọc">
      ${textAt(10,28,"Ứng viên sau fusion","svg-title")}
      ${textAt(914,28,"Xác suất sau lọc","svg-title guarded")}
      <polygon id="gateLegal" points="381,45 470,27 470,206 381,226" class="guard-plane legal-plane"/>
      <polygon id="gatePlausible" points="640,45 730,27 730,206 640,226" class="guard-plane plausible-plane"/>
      <g id="gateLegalLabel">${svgBox(365,9,169,23,"inverse-box")}${textAt(376,25,"1 · Legal token mask","inverse mono")}</g>
      <g id="gatePlausibleLabel">${svgBox(611,9,222,23,"red-box")}${textAt(622,25,"2 · Contextual plausibility","inverse mono")}</g>
      ${fields}
    </svg>
    <div class="guard-ledger">
      <div class="guard-caption">
        <strong id="guardReason"></strong>
        <div class="seq">z<sub>c</sub>(${tokenTag(candidate.token_id)}) − max z<sub>c</sub> = ${fmt(margin)} <span class="compare">${margin < cutoff ? "&lt;" : "≥"}</span> log β = ${fmt(cutoff)}</div>
      </div>
      <div id="guardAllowed" class="phase"></div>
    </div>
    <table class="probtable defend-chart">
      <thead><tr><th>Token</th><th>p sau fusion</th><th>p sau guard</th><th>Trạng thái guard</th></tr></thead>
      <tbody>${rows.map(item => `<tr class="${item === candidate ? "focus" : ""}"><td>${tokenTag(item.token_id)}</td>
        <td>${probabilityCell("fused")}</td><td>${probabilityCell("guarded")}</td><td class="guard-result">—</td></tr>`).join("")}</tbody>
    </table>
    <div class="notation">${d.matched_stress_token
      ? `Stress CAD tại cùng prefix cho ${esc(label(candidate.token_id))} đạt ${formatProb(prob(d.matched_stress_token.fused_logprob))} trước guard.`
      : "Hai lịch sử beam đã phân kỳ. Xác suất trước và sau guard tại đây lấy từ cùng prefix của Guarded stress CAD."}
      Guard kiểm soát token ở bước suy luận, không chấm factuality.</div>
  `);
  const tokens = rows.map((item, i) => ({
    item, end: $("guardEnd" + i),
    in: route("guardIn" + i, "guardChip" + i),
    legal: route("guardLegal" + i, "guardChip" + i),
    out: route("guardOut" + i, "guardChip" + i)
  }));
  const table = all(".defend-chart tbody tr").map(row => ({
    row, cells: all(".probcell", row), result: row.querySelector(".guard-result")
  }));
  return p => {
    opacity($("gateLegal"), .45 + .55 * phase(p, .16, .35));
    opacity($("gatePlausible"), .45 + .55 * phase(p, .38, .58));
    $("guardReason").textContent = p < .32 ? "Đưa ứng viên qua legal token mask"
      : p < .60 && candidate.legal ? "Token hợp lệ · đang qua ngưỡng context" : reason;
    $("guardAllowed").textContent = p >= .75
      ? `${integer(beam.allowed_count)} token qua guard · fallback ${beam.fallback ? "có" : "không"}` : "";
    tokens.forEach((token, i) => {
      const local = phase(p, .024 * i, .81 + .026 * i);
      if (local < .39) {
        token.in(phase(local, 0, .39), phase(local, 0, .10));
      } else if (local < .69 && token.item.legal) {
        token.legal(phase(local, .39, .69), 1);
      } else {
        const branch = phase(local, token.item.legal ? .69 : .39, 1);
        token.out(branch, token.item.kept ? 1 - phase(branch, .60, 1) : 1 - phase(branch, 0, .72));
      }
      const shown = phase(p, .62 + .023 * i, .86 + .02 * i);
      opacity(token.end, shown);
      const {row, cells, result} = table[i];
      paintCell(cells[0], prob(token.item.fused_logprob), 1, true);
      paintCell(cells[1], prob(token.item.guarded_logprob), shown, shown >= .72);
      row.classList.toggle("removed", !token.item.kept && shown >= .64);
      row.classList.toggle("survived", token.item.kept && shown >= .64);
      result.textContent = shown < .72 ? "—" : token.item.kept ? "Qua guard"
        : !token.item.legal ? "Bị legal mask loại" : "Dưới ngưỡng β";
    });
  };
}

function beamFrame(frame) {
  const active = frame.active;
  const expanded = frame.expansions;
  const sy = i => active.length === 1 ? 150 : 69 + i * 162 / (active.length - 1);
  const ey = i => expanded.length === 1 ? 150 : 58 + i * 182 / (expanded.length - 1);
  const guide = `
    <path class="beam-axis" d="M40 36 V270 M256 36 V270 M586 36 V270 M1123 36 V270"/>
    ${textAt(22,28,"t = 0","mono")}${textAt(266,28,`t = ${frame.step-1} · ACTIVE PREFIXES`,"mono")}
    ${textAt(605,28,`t = ${frame.step} · CANDIDATES`,"mono")}${textAt(990,28,"CUMULATIVE LOG P","mono")}
    <circle class="beam-start" cx="41" cy="150" r="5"/>
    ${textAt(20,173,"⟨start⟩","mono")}`;
  const history = active.map((node,i) =>
    `<path class="beam-history" d="M46 150 C132 150 144 ${sy(i)} 240 ${sy(i)} H256"/>`).join("");
  const links = expanded.map((node, i) => {
    const parent = active.findIndex(item => item.beam_index === node.parent_beam);
    return `<path pathLength="1" data-link="${i}" class="link moving-link" d="M553 ${sy(parent)} C575 ${sy(parent)} 578 ${ey(i)} 607 ${ey(i)}"/>`;
  }).join("");
  const activeNodes = active.map((node, i) => {
    const text = decodePrefix(node.prefix_ids);
    const short = text.length > 34 ? "…" + text.slice(-34) : text;
    return `<g class="beam-root"><rect x="256" y="${sy(i)-14}" width="297" height="28" class="beam-active"/>
      <text x="266" y="${sy(i)+4}"><title>${esc(text)} · score ${fmt(node.total)}</title>B${node.beam_index+1} · ${esc(short)}</text></g>`;
  }).join("");
  const childNodes = expanded.map((node,i) => {
    const text = decodePrefix(node.prefix_ids);
    const short = text.length > 41 ? "…" + text.slice(-41) : text;
    return `<g class="beam-node" tabindex="0" role="button" aria-label="Xem nhánh ${i+1}" data-status="${esc(node.status)}">
      <rect x="607" y="${ey(i)-13}" width="373" height="26" class="beam-child"/>
      <text x="617" y="${ey(i)+4}"><title>${esc(text)} · ID ${node.token_id}</title>${esc(short)} <tspan font-weight="700">[${esc(label(node.token_id).slice(0, 12))}]</tspan></text>
      <text x="993" y="${ey(i)+4}" class="mono">${esc(node.status)} · ${fmt(node.total)}</text></g>`;
  }).join("");
  return guide + history + links + activeNodes + childNodes;
}

function mountDecide(d) {
  const run = currentRun();
  const frames = run.frames;
  const winner = run.result.token_ids;
  const winnerPrefix = frames.map(frame => {
    const matches = frame.expansions.filter(node =>
      node.prefix_ids.every((id, j) => id === winner[j]));
    return Math.max(1, ...matches.map(node => node.prefix_ids.length));
  });
  winnerPrefix.forEach((size, i) => {
    if (i > 0) winnerPrefix[i] = Math.max(size, winnerPrefix[i - 1]);
  });
  scene(`
    ${figure("6.1", "Cây beam theo frame · log-probability tích lũy", `${frames.length} frame · beam width ${run.settings.beam_size}`)}
    <div class="beamtoolbar">
      <select id="method" aria-label="Phương pháp decoding">${Object.keys(d.runs).map(name =>
        `<option ${name === state.method ? "selected" : ""}>${esc(name)}</option>`).join("")}</select>
      <button id="backstep" aria-label="Bước beam trước">‹</button>
      <input type="range" id="step" min="0" max="${frames.length - 1}" value="0" aria-label="Bước beam search">
      <button id="forwardstep" aria-label="Bước beam sau">›</button>
      <strong id="beamStep"></strong><span class="small">beam width ${run.settings.beam_size}</span>
    </div>
    <div class="beamwrap"><svg class="beamarea" viewBox="0 0 1140 278" id="beam" role="img" aria-label="Cây beam search"></svg></div>
    <div class="legend">
      <span><i class="key blue"></i>Giữ lại</span><span><i class="key red"></i>Loại</span>
      <span><i class="key green"></i>Kết thúc</span><span>Score = cumulative log-probability chưa chuẩn hóa độ dài</span>
    </div>
    <div class="winner">
      <div class="winner-tag"><span>Đường đến chuỗi thắng</span><strong id="winnerScore"></strong></div>
      <div id="winnerText"></div>
    </div>
    <div class="beam-inspect seq" id="beamInspect">Chọn nhánh để xem prefix, token và điểm theo trace.</div>
    <div class="notation">Trục từ start tóm tắt prefix. Đường cong ở frame hiện tại nối đúng parent–child đã xét.</div>
  `);
  const svg = $("beam");
  const slider = $("step");
  let shown = -1;
  let nodes = [], links = [], roots = [];
  const jump = index => {
    pause();
    state.elapsed = (clamp(index, 0, frames.length - 1) + .99999) * FRAME_MS;
    paint();
  };
  slider.oninput = event => jump(Number(event.target.value));
  on("backstep", () => jump(shown - 1));
  on("forwardstep", () => jump(shown + 1));
  $("method").onchange = event => {
    pause();
    state.method = event.target.value;
    state.elapsed = 0;
    mount();
  };
  return p => {
    const framePosition = p * frames.length;
    const index = Math.min(frames.length - 1, Math.floor(framePosition + 1e-8));
    const local = framePosition - index;
    const frame = frames[index];
    if (index !== shown) {
      svg.innerHTML = beamFrame(frame);
      nodes = all(".beam-node", svg);
      links = all("[data-link]", svg);
      roots = all(".beam-root", svg);
      $("beamInspect").textContent = "Chọn nhánh để xem prefix, token và điểm theo trace.";
      nodes.forEach((node, i) => {
        const item = frame.expansions[i];
        const inspect = () => {
          pause();
          $("beamInspect").textContent = `t=${frame.step} · B${item.parent_beam + 1} → ${label(item.token_id)} · ${item.status} · ${fmt(item.total)} · ${decodePrefix(item.prefix_ids)}`;
        };
        node.onclick = inspect;
        node.onkeydown = event => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            inspect();
          }
        };
      });
      slider.value = index;
      $("beamStep").textContent = `${frame.step} / ${frames.length}`;
      $("backstep").disabled = index === 0;
      $("forwardstep").disabled = index === frames.length - 1;
      shown = index;
    }
    roots.forEach(el => opacity(el, .68 + .32 * phase(local, 0, .28)));
    nodes.forEach((node, i) => {
      const arrive = smooth(phase(local, .17 + i * .053, .56 + i * .042));
      const draw = phase(local, i * .052, .53 + i * .042);
      const faded = node.dataset.status === "pruned" ? .63 : 1;
      opacity(node, arrive * mix(1, faded, phase(local, .66, 1)));
      node.style.setProperty("--lift", `${5 * (1 - arrive)}px`);
      links[i].style.setProperty("--dash", 1 - draw);
      links[i].classList.toggle("finished", node.dataset.status === "finished");
      links[i].classList.toggle("pruned", node.dataset.status === "pruned" && local >= .84);
      links[i].classList.toggle("moving-link", local < .95);
      opacity(links[i], draw * mix(1, faded, phase(local, .66, 1)));
    });
    const prevPrefix = index > 0 ? winnerPrefix[index - 1] : 1;
    const prefixLength = p === 1 ? winner.length : local >= .57 ? winnerPrefix[index] : prevPrefix;
    $("winnerText").textContent = decodePrefix(winner.slice(0, prefixLength));
    $("winnerScore").textContent = prefixLength === winner.length
      ? `· Score ${fmt(run.result.cumulative_logprob)}` : "";
  };
}

function headlineChunks(prediction) {
  return prediction.match(/\S+\s*/g) ?? [];
}

function mountReveal(d) {
  const methods = Object.entries(d.runs);
  const featured = d.runs[GUARD];
  const generated = featured.result.token_ids.slice(1);
  const groupSize = Math.ceil(generated.length / 5);
  const spans = [];
  for (let i = 0; i < generated.length; i += groupSize) {
    const tokens = generated.slice(i, i + groupSize);
    spans.push({from:i+1, to:i+tokens.length, text:tokens.map(label).join(" ")});
  }
  const {candidate, frame} = focusData(d);
  scene(`
    ${figure("7.1", "Mẫu tiêu đề sinh · dấu vết token · bảng đối chiếu", d.case_id)}
    <div class="specimen">
      <div class="specimen-meta"><span>Diagnostic output · Guarded stress CAD · không phải cấu hình final</span>
        <span>${featured.frames.length} frame · ${esc(featured.result.stop_reason.toUpperCase())} · cumulative log p ${fmt(featured.result.cumulative_logprob)}</span></div>
      <h3 id="featuredHeadline">${headlineChunks(featured.prediction).map(word => `<span>${esc(word)}</span>`).join("")}</h3>
      <div id="reference">Tham chiếu · ${esc(d.reference)}</div>
    </div>
    <div class="provenance-heading"><span>Token sinh · Guarded stress CAD (diagnostic)</span><span>${generated.length} token IDs gồm EOS</span></div>
    <div class="token-provenance">
      ${spans.map(({from,to,text}) => `<div class="token-span"><strong>${esc(text)}</strong><span>Vị trí ${from}–${to}</span></div>`).join("")}
      <div class="token-span guard-outcome"><strong>× ${esc(label(candidate.token_id))}</strong><span>Guard · step ${frame.step} · ${formatProb(prob(candidate.fused_logprob))} → ${formatProb(prob(candidate.guarded_logprob))}</span></div>
    </div>
    <div class="summaryrows">
      <div class="label">Cấu hình giải mã</div><div class="label">Tiêu đề thực nghiệm</div>
      <div class="label">Token · dừng</div><div class="label" title="Cumulative log-probability đã chuẩn hóa độ dài">Sequence score</div>
      ${methods.map(([name, run]) => `
        <div class="method reveal-part">${esc(name)}<div class="condition">${run.input_method} · α=${run.settings.alpha}${run.settings.legal_mask ? " · guard" : ""}</div></div>
        <div class="head" aria-label="${esc(run.prediction)}">${headlineChunks(run.prediction).map(word =>
          `<span>${esc(word)}</span>`).join("")}</div>
        <div class="reveal-part reveal-metric"><output>—</output> · ${esc(run.result.stop_reason)}</div>
        <div class="reveal-part reveal-metric"><output>—</output></div>`).join("")}
    </div>
    <div class="final-line"><span id="finalStatus"></span><div class="budget"><i id="finalFill"></i></div></div>
    <div class="notation">Dải token ghi thứ tự sinh. Sequence score là điểm tìm kiếm chuẩn hóa độ dài. Hai bài chưa được chấm factuality, ROUGE hoặc BERTScore.</div>
  `);
  const hero = all("#featuredHeadline span");
  const tokenGroups = all(".token-span");
  const titles = all(".summaryrows .head").map(el => all("span", el));
  const parts = all(".reveal-part");
  const metrics = all(".reveal-metric output");
  return p => {
    const writing = phase(p, 0, .51);
    hero.forEach((word,j) => opacity(word, clamp(writing * (hero.length + 1) - j)));
    opacity($("reference"), .45 + .55 * phase(p, 0, .22));
    tokenGroups.forEach((group,i) => opacity(group, .16 + .84 * phase(p, .16 + i * .065, .48 + i * .07)));
    methods.forEach(([, run], i) => {
      const sweep = phase(p, .04 + i * .098, .37 + i * .098);
      const words = titles[i];
      words.forEach((word, j) => opacity(word, clamp(sweep * (words.length + 1) - j)));
      for (let j = 0; j < 3; j++) opacity(parts[3 * i + j], phase(sweep, 0, .35));
      metrics[2 * i].textContent = sweep >= .83 ? run.result.token_ids.length - 1 : "—";
      metrics[2 * i + 1].textContent = sweep >= .98 ? fmt(run.result.sequence_score) : "—";
    });
    width($("finalFill"), smooth(phase(p, .80, 1)));
    $("finalStatus").textContent = p === 1 ? "Hoàn tất replay · 7/7" : "Đưa kết quả vào vùng so sánh";
  };
}

const mountScene = [mountRead, mountEncode, mountChallenge, mountContrast, mountDefend, mountDecide, mountReveal];
let drawScene;
const rail = $("rail");
rail.innerHTML = STAGES.map(([name], index) =>
  `<button data-stage="${index}"><span class="num">0${index + 1}</span>${name}</button>`).join("");
const stageButtons = all("[data-stage]", rail);

function paint() {
  const p = clamp(state.elapsed / duration(state.stage));
  const durations = STAGES.map((_, index) => duration(index));
  const earlier = durations.slice(0, state.stage).reduce((a,b) => a + b, 0);
  const total = durations.reduce((a,b) => a + b, 0);
  const global = (earlier + p * durations[state.stage]) / total;
  $("canvas").dataset.progress = p.toFixed(4);
  width($("sceneProgress"), p);
  width($("progress"), global);
  $("replayProgress").setAttribute("aria-valuenow", Math.round(global * 100));
  drawScene(p);
}

function mount() {
  const d = currentCase();
  const [name, title, description] = STAGES[state.stage];
  stageButtons.forEach((button, i) => {
    button.classList.toggle("on", i === state.stage);
    button.classList.toggle("done", i < state.stage || state.complete);
    if (i === state.stage) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  $("stageNo").textContent = `0${state.stage + 1} / 07 · ${name}`;
  $("stageTitle").textContent = title;
  $("stageDesc").textContent = description;
  $("foot").textContent = `${d.case_id} · ${d.source_tokens.toLocaleString("vi-VN")} source tokens · validation replay`;
  $("prev").disabled = state.stage === 0;
  $("next").disabled = state.stage === STAGES.length - 1;
  $("canvas").dataset.scene = name;
  drawScene = mountScene[state.stage](d);
  paint();
}

function updatePlay() {
  const play = $("play");
  $("status").textContent = state.complete ? "● Hoàn tất" : "● Offline replay";
  play.textContent = state.playing ? "Ⅱ Tạm dừng" : state.complete ? "▸ Trình diễn lại"
    : state.elapsed > 0 || state.stage > 0 ? "▸ Tiếp tục" : "▸ Trình diễn";
}

function pause() {
  state.playing = false;
  state.last = null;
  if (state.raf !== null) cancelAnimationFrame(state.raf);
  state.raf = null;
  updatePlay();
}

function advance(millis) {
  state.elapsed += millis;
  while (state.elapsed >= duration(state.stage)) {
    const remainder = state.elapsed - duration(state.stage);
    state.elapsed = duration(state.stage);
    paint();
    if (state.stage === STAGES.length - 1) {
      state.complete = true;
      stageButtons.at(-1).classList.add("done");
      pause();
      return;
    }
    state.stage += 1;
    state.elapsed = remainder;
    mount();
  }
  paint();
}

function tick(now) {
  state.raf = null;
  if (!state.playing) return;
  const delta = state.last === null ? 0 : now - state.last;
  state.last = now;
  advance(delta * state.rate);
  if (state.playing) state.raf = requestAnimationFrame(tick);
}

function start() {
  if (state.complete) reset();
  state.playing = true;
  state.last = null;
  updatePlay();
  state.raf = requestAnimationFrame(tick);
}

function reset() {
  pause();
  Object.assign(state, {stage: 0, elapsed: 0, complete: false, method: GUARD, encoder: "IS0", attention: "0"});
  mount();
  updatePlay();
}

function navigate(stage) {
  pause();
  state.stage = clamp(stage, 0, STAGES.length - 1);
  state.elapsed = 0;
  state.complete = false;
  mount();
  updatePlay();
}

on("play", () => state.playing ? pause() : start());
on("reset", reset);
on("prev", () => navigate(state.stage - 1));
on("next", () => navigate(state.stage + 1));
on("results", () => { pause(); $("resultsDialog").showModal(); });
on("about", () => { pause(); $("dialog").showModal(); });
$("speed").onchange = event => { state.rate = Number(event.target.value); };
$("case").onchange = event => {
  state.caseIndex = Number(event.target.value);
  reset();
};
stageButtons.forEach((button, i) => { button.onclick = () => navigate(i); });
mount();
