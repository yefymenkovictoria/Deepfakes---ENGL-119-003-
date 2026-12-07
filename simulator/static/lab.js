// Copyright (C) 2026 Victoria Yefymenko
// SPDX-License-Identifier: AGPL-3.0-or-later
// Author: Victoria Yefymenko - ENGL 119 Section 003
//
// The Safeguard Lab (below the stage): the audience plays defender and attacker.
//   Defender: switch each layer on/off; move the detector threshold, the hash threshold and
//             the watermark strength, and watch the false-positive / missed rates move.
//   Attacker: one "attack budget" slider over the chosen attacks; every layer is re-checked.
//   Curves:   detector score, watermark recovery, hash distance and the combined catch rate
//             against the attack budget (crude vs high-quality fakes, when both were run).
//   Verdict:  the layer stack (points: detector 1, watermark 2, hash 1, human 2; flagged at 3).
//   Quiz:     real or fake, with a confidence slider, then the overconfidence gap.
//   Story:    a guided 4-step tour for the booth.
// Every number here is DEMO-MEASURED on this laptop; the "published" lines are quoted from
// the research (sent by the server from safeguards.PUBLISHED) and never mixed with them.
// Nothing is stored: Stop clears the page and the server forgets everything.
(() => {
const $ = (id) => document.getElementById(id);
const LAYERS = ["detection", "watermark", "hash", "literacy"];
const WEIGHT = {detection: 1, watermark: 2, hash: 1, literacy: 2};
const FLAG_AT = 3;                        // points needed to flag a frame as synthetic
const WM_OK = 0.9;                        // watermark "recovered" at 90 % of bits (as the server)
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const QUALITY_NAME = {high: "high-quality fake", standard: "standard fake", crude: "crude fake"};

let PUB = {};
let storyAt = 0;                          // Story Mode step (declared early: setBudget reads it)
const S = {                               // everything the page knows (memory only)
  live: null,                             // last /api/lab/live answer
  atk: null,                              // last attack result (budget > 0)
  curves: {},                             // quality -> curve answer
  on: {detection: true, watermark: true, hash: true, literacy: true},
  thr: {det: 0.5, hash: 10}, step: 28,
  budget: 0, quiz: null, humanDecision: null,
};

// ------------------------------------------------------------------ small helpers
const el = (tag, cls, text) => { const e = document.createElement(tag); if(cls) e.className = cls; if(text !== undefined) e.textContent = text; return e; };
const pct = (x) => `${Math.round(100 * x)}%`;
const mean = (a) => a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN;
const debounce = (f, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => f(...a), ms); }; };
const enabledAttacks = () => [...document.querySelectorAll("#attackbar input[data-a]:checked")].map(c => c.dataset.a);
async function post(url, body){
  const r = await fetch(url, {method: "POST", headers: {...Demo.hdr(), "Content-Type": "application/json"}, body: JSON.stringify(body || {})});
  const j = await r.json();
  if(!r.ok) throw new Error(j.error || "server error");
  return j;
}

// Smooth number change (skipped with reduced motion).
function tween(node, to, fmt){
  const from = parseFloat(node.dataset.v);
  node.dataset.v = to;
  if(REDUCED || !isFinite(from) || !isFinite(to) || from === to){ node.firstChild ? node.firstChild.nodeValue = fmt(to) : node.prepend(fmt(to)); return; }
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / 350), e = 1 - Math.pow(1 - k, 3);
    if(node.dataset.v != to) return;                          // a newer value took over
    node.firstChild.nodeValue = fmt(from + (to - from) * e);
    if(k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ------------------------------------------------------------------ published lines
function showPublished(pub){
  if(pub) PUB = pub;
  document.querySelectorAll(".published[data-k]").forEach(p => {
    const t = (PUB[p.dataset.k] || "").replaceAll("->", "→");
    const i = t.indexOf(":");
    p.replaceChildren();
    if(i < 0){ p.textContent = t; return; }
    p.append(el("cite", "", t.slice(0, i)), " " + t.slice(i + 1).trim());
  });
}

// ------------------------------------------------------------------ the four layer cards
function setLayer(k, {value, unit, state, label, reason, meter}){
  const v = $("V-" + k);
  if(typeof value === "number"){
    if(!v.firstChild || v.firstChild.nodeType !== 3){ v.replaceChildren(document.createTextNode("")); }
    if(unit !== undefined && !v.querySelector("small")) v.append(el("small", "", unit));
    if(v.querySelector("small")) v.querySelector("small").textContent = unit || "";
    tween(v, value, (x) => String(Math.round(x)));
  }else{ v.replaceChildren(document.createTextNode(value)); v.dataset.v = ""; }
  const chip = $("S-" + k), prev = chip.dataset.state;
  chip.textContent = label || state;
  chip.className = "state " + (state || "") + (prev && state && prev !== state ? " flash" : "");
  chip.dataset.state = state || "";
  chip.dataset.tip = "Published: " + (PUB[k] || "").replaceAll("->", "→");
  $("R-" + k).textContent = reason || "";
  $("L-" + k).classList.toggle("failed", state === "failed");
  if(meter !== undefined) $("M-" + k).style.width = Math.max(0, Math.min(100, meter)) + "%";
}

// Which result the cards show: the clean live fake (budget 0) or the attacked one.
function current(){
  if(S.budget > 0 && S.atk) return {res: S.atk.attacked, what: S.atk.attack};
  return S.live && S.live.ready ? {res: S.live.results, what: null} : null;
}

// Did each layer catch the fake? (thresholds applied here, so sliders act instantly)
function caught(res){
  return {detection: res.detection.score >= S.thr.det, watermark: res.watermark.score >= WM_OK,
          hash: res.hash.score <= S.thr.hash};
}

function renderCards(){
  const cur = current();
  LAYERS.forEach(k => $("L-" + k).classList.toggle("attacked", !!(cur && cur.what) && k !== "literacy"));
  if(cur){
    const r = cur.res, c = caught(r), after = cur.what ? `After ${cur.what}: ` : "";
    const d = r.detection.score;
    setLayer("detection", {value: 100 * d, unit: "%", meter: 100 * d,
      state: !c.detection ? "failed" : d >= S.thr.det + 0.15 ? "holding" : "degraded",
      reason: after + (c.detection ? (d >= S.thr.det + 0.15 ? "flags this frame as likely synthetic." : "still flags it, but only just above the threshold.")
                                   : "scores the fake below the threshold: to the detector it looks real.")});
    const w = r.watermark.score;
    setLayer("watermark", {value: 100 * w, unit: "% bits", meter: (w - 0.5) * 200,
      state: w >= 0.98 ? "holding" : c.watermark ? "degraded" : "failed",
      reason: after + (w >= 0.98 ? "the hidden 32-bit mark reads back perfectly." : c.watermark ? "the mark still reads, with some bits flipped."
                                 : `only ${pct(w)} of bits read back (50% is a coin toss): the mark is gone.`)});
    const h = r.hash.score, own = S.live && S.live.ready ? S.live.results.hash.real_distance : null;
    setLayer("hash", {value: h, unit: "/ 64 bits", meter: 100 - h * 100 / 32,
      state: !c.hash ? "failed" : h <= S.thr.hash / 2 ? "holding" : "degraded",
      reason: after + (c.hash ? "close enough to a blocklisted fake to be matched." : "too far from every blocklisted fake: it gets re-posted.")
        + (own !== null && own <= S.thr.hash && !cur.what ? " Your real frame matches too: the blocklist also blocks the original." : "")});
  }
  $("T-detection").style.left = (100 * S.thr.det) + "%";
  $("T-hash").style.left = (100 - S.thr.hash * 100 / 32) + "%";
  // Human literacy: from this visitor's test (or chance until then).
  if(S.humanDecision === true){
    setLayer("literacy", {value: S.quiz ? S.quiz.accuracy : "FLAGGED", unit: S.quiz ? "% right" : "",
      meter: S.quiz ? S.quiz.accuracy : 100, state: "holding", label: "frame flagged",
      reason: S.quiz ? `You flagged this fake. Your quiz accuracy is ${S.quiz.accuracy}%.` : "You flagged this synthetic frame for human review."});
  }else if(S.quiz){
    const a = S.quiz.accuracy;
    setLayer("literacy", {value: a, unit: "% right", meter: a, state: a >= 80 ? "holding" : a >= 60 ? "degraded" : "failed",
      reason: `You felt ${S.quiz.confidence}% sure` + (S.quiz.gap > 0 ? `: overconfident by ${S.quiz.gap} points.` : "; well calibrated.")});
  }
  const flagButton = $("humanFlag");
  flagButton.disabled = !cur || !S.on.literacy;
  flagButton.textContent = S.humanDecision === true ? "Clear my flag" : "Flag this fake";
  flagButton.setAttribute("aria-pressed", String(S.humanDecision === true));
  $("humanFlagNote").textContent = S.humanDecision === true ? "Your flag holds this frame in the literacy and combined views." : "Inspect the frame, then choose whether to hold it for review.";
  LAYERS.forEach(k => {                                     // a switched-off layer says so
    const on = S.on[k];
    $("L-" + k).classList.toggle("off", !on);
    if(!on){ const c = $("S-" + k); c.textContent = "off"; c.className = "state off"; c.dataset.state = "off"; }
  });
  renderRates(); renderVerdict();
}

// Defender trade-offs: demo-measured rates from this session's recent frames.
function renderRates(){
  const p = S.live && S.live.pools;
  const rate = (arr, f) => arr && arr.length ? `${Math.round(100 * arr.filter(f).length / arr.length)}% (n=${arr.length})` : "–";
  $("O-det").textContent = S.thr.det.toFixed(2);
  $("O-hash").textContent = `${S.thr.hash} bits`;
  $("O-wm").textContent = String(S.step);
  if(!p) return;
  $("FP-det").textContent = rate(p.det_real, v => v >= S.thr.det);
  $("FN-det").textContent = rate(p.det_fake, v => v < S.thr.det);
  $("FP-hash").textContent = rate(p.hash_innocent.filter(v => v < 64), v => v <= S.thr.hash);
  $("FN-hash").textContent = rate(p.hash_edited, v => v > S.thr.hash);
  if(S.live.psnr){
    $("PSNR").textContent = `${S.live.psnr.toFixed(1)} dB`;
    $("PSNRnote").textContent = S.live.psnr >= 40 ? "invisible (above 40 dB)" : "may be visible (below 40 dB)";
  }
}

// ------------------------------------------------------------------ verdict (layer stack)
function humanP(){ return S.quiz ? S.quiz.accuracy / 100 : 0.5; }

function renderVerdict(){
  const cur = current();
  let pts = 0;
  LAYERS.forEach(k => {
    const li = document.querySelector(`#stack li[data-k="${k}"]`), b = $("P-" + k);
    li.classList.toggle("off", !S.on[k]);
    li.classList.remove("caught", "missed");
    if(!S.on[k]){ b.textContent = "off"; return; }
    if(k === "literacy"){
      if(!cur){ b.textContent = "–"; return; }
      if(S.humanDecision === true){ li.classList.add("caught"); b.textContent = `+${WEIGHT.literacy}`; pts += WEIGHT.literacy; }
      else b.textContent = `${Math.round(100 * humanP())}%`;
      return;
    }
    if(!cur){ b.textContent = "–"; return; }
    const ok = caught(cur.res)[k];
    li.classList.add(ok ? "caught" : "missed");
    b.textContent = ok ? `+${WEIGHT[k]}` : "0";
    if(ok) pts += WEIGHT[k];
  });
  const v = $("verdict"), total = $("total");
  if(!cur){
    total.textContent = "–"; v.textContent = "Waiting for the fake."; v.className = "verdict-line";
    $("combinedTotal").textContent = "–"; $("combinedVerdict").textContent = v.textContent;
    $("combinedVerdict").className = v.className; $("combinedRate").textContent = "";
    Demo.renderSafeguardViews(null);
    return;
  }
  total.textContent = String(pts);
  const human = S.on.literacy ? Math.round(100 * humanP()) : 0;
  if(pts >= FLAG_AT){ v.textContent = "Flagged by the combined safeguards."; v.className = "verdict-line flagged"; }
  else if(S.on.literacy && S.humanDecision === true){ v.textContent = "A person flagged it; the stack is holding for one more signal."; v.className = "verdict-line maybe"; }
  else if(S.on.literacy && pts + WEIGHT.literacy >= FLAG_AT){
    v.textContent = `Only flagged if a person spots it (${human}% of the time${S.quiz ? ", from your test" : ", at chance"}).`; v.className = "verdict-line maybe"; }
  else { v.textContent = "Passes as real: no combination of the layers that are on can flag it."; v.className = "verdict-line passes"; }
  $("combinedTotal").textContent = String(pts);
  $("combinedVerdict").textContent = v.textContent;
  $("combinedVerdict").className = v.className;
  // Combined catch rate at this budget, from the curve (demo-measured).
  const c = S.curves[Demo.quality];
  if(c){
    const i = Math.round(S.budget * 10), row = c.rows[i];
    const fires = ["detection", "watermark", "hash"].filter(k => S.on[k])
      .map(k => `${k === "detection" ? "detector" : k} ${pct(singleRate(row, k))}`);
    $("verdictRate").textContent = `Demo-measured at budget ${S.budget.toFixed(2)}: the stack flags ${pct(catchRate(row))} of recent fake frames.` +
      (fires.length ? ` Each layer's own rule fires on: ${fires.join(", ")}.` : "");
    $("combinedRate").textContent = $("verdictRate").textContent;
  } else {
    $("combinedRate").textContent = "Combined catch rate appears after enough frames are collected.";
  }
  Demo.renderSafeguardViews({results: cur.res, caught: caught(cur.res), enabled: S.on,
    humanFlagged: S.on.literacy && S.humanDecision === true,
    combinedBlocked: pts >= FLAG_AT,
    humanReview: pts < FLAG_AT && S.on.literacy && (S.humanDecision === true || pts + WEIGHT.literacy >= FLAG_AT)});
}

// Per frame: points from the technical layers; the human layer adds 2 with probability p.
function frameCaught(row, j){
  let s = 0;
  if(S.on.detection && row.det[j] >= S.thr.det) s += 1;
  if(S.on.watermark && row.wm[j] >= WM_OK) s += 2;
  if(S.on.hash && row.hash[j] <= S.thr.hash) s += 1;
  if(s >= FLAG_AT) return 1;
  if(S.on.literacy && s + 2 >= FLAG_AT) return humanP();
  return 0;
}
function catchRate(row){ return mean(row.det.map((_, j) => frameCaught(row, j))); }
function singleRate(row, k){
  const f = {detection: (j) => row.det[j] >= S.thr.det, watermark: (j) => row.wm[j] >= WM_OK, hash: (j) => row.hash[j] <= S.thr.hash}[k];
  return mean(row.det.map((_, j) => f(j) ? 1 : 0));
}

// ------------------------------------------------------------------ charts (inline SVG)
const NS = "http://www.w3.org/2000/svg";
const G = {w: 360, h: 188, l: 40, r: 14, t: 10, b: 28};
const SERIES_ORDER = ["high", "standard", "crude"];          // colour follows the quality, always
const svgEl = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for(const k in attrs) e.setAttribute(k, attrs[k]); if(text !== undefined) e.textContent = text; return e; };

const CHARTS = {
  det: {y: [0, 1], fmt: (v) => pct(v), ticks: [0, 0.5, 1], val: (row) => mean(row.det), thr: () => S.thr.det, thrLabel: () => `threshold ${S.thr.det.toFixed(2)}`},
  wm: {y: [0.4, 1], fmt: (v) => pct(v), ticks: [0.5, 0.75, 1], val: (row) => mean(row.wm), thr: () => WM_OK, thrLabel: () => "recovered 90%", chance: 0.5},
  hash: {y: [0, 32], fmt: (v) => `${Math.round(v)} bits`, ticks: [0, 16, 32], val: (row) => mean(row.hash), thr: () => S.thr.hash, thrLabel: () => `match within ${S.thr.hash}`},
  all: {y: [0, 1], fmt: (v) => pct(v), ticks: [0, 0.5, 1], val: (row) => catchRate(row), context: true},
};

function drawCharts(){
  const qs = SERIES_ORDER.filter(q => S.curves[q]);
  const lg = $("legend"); lg.replaceChildren();
  if(qs.length > 1) qs.forEach(q => { const s = el("span"); const i = el("i", q === Demo.quality ? "" : "dash"); i.style.background = q === "high" ? "var(--series-hq)" : q === "crude" ? "var(--series-crude)" : "var(--ink-2)";
    if(q !== Demo.quality){ i.style.background = ""; i.style.color = q === "high" ? "var(--series-hq)" : q === "crude" ? "var(--series-crude)" : "var(--ink-2)"; }
    s.append(i, QUALITY_NAME[q]); lg.append(s); });
  for(const [id, spec] of Object.entries(CHARTS)) drawChart($("C-" + id).querySelector("svg"), spec, qs);
  $("curveStatus").textContent = qs.length ? `Measured on the ${S.curves[Demo.quality] ? S.curves[Demo.quality].frames : 0} most recent fake frames ` +
    `(${QUALITY_NAME[Demo.quality]}), at 11 budget steps, with the attacks ticked above. Hover a chart for values.` : "The curves appear after a few seconds of swapping.";
}

function drawChart(svg, spec, qs){
  const {w, h, l, r, t, b} = G;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.replaceChildren();
  const X = (x) => l + x * (w - l - r), Y = (v) => t + (1 - (v - spec.y[0]) / (spec.y[1] - spec.y[0])) * (h - t - b);
  const clampY = (v) => Y(Math.max(spec.y[0], Math.min(spec.y[1], v)));
  const grid = svgEl("g", {class: "grid"});
  spec.ticks.forEach(v => { grid.append(svgEl("line", {x1: l, x2: w - r, y1: Y(v), y2: Y(v)}));
    svg.append(svgEl("text", {x: l - 6, y: Y(v) + 4, "text-anchor": "end"}, spec.fmt(v))); });
  svg.append(grid);
  [0, 1].forEach(x => svg.append(svgEl("text", {x: X(x), y: h - 8, "text-anchor": x === 0 ? "start" : "end"}, x === 0 ? "0 no edit" : "1 strongest")));
  svg.append(svgEl("text", {x: (l + w - r) / 2, y: h - 8, "text-anchor": "middle"}, "attack budget →"));
  if(spec.chance) svg.append(svgEl("text", {x: w - r, y: Y(spec.chance) - 4, "text-anchor": "end"}, "coin toss"));
  if(spec.thr){
    svg.append(svgEl("line", {class: "thr", x1: l, x2: w - r, y1: clampY(spec.thr()), y2: clampY(spec.thr())}));
    svg.append(svgEl("text", {class: "thr-label", x: l + 4, y: clampY(spec.thr()) - 5}, spec.thrLabel()));
  }
  if(!qs.length){ svg.append(svgEl("text", {class: "empty", x: (l + w - r) / 2, y: (t + h - b) / 2, "text-anchor": "middle"}, "no data yet")); return; }
  // context line (combined chart): the best single layer at each budget, thin grey
  const cur = S.curves[Demo.quality];
  const ons = ["detection", "watermark", "hash"].filter(k => S.on[k]);
  if(spec.context && cur && ons.length){
    const ys = cur.rows.map(row => Math.max(...ons.map(k => singleRate(row, k))));
    svg.append(svgEl("path", {class: "line ctx", d: ys.map((v, i) => `${i ? "L" : "M"}${X(i / 10).toFixed(1)},${Y(v).toFixed(1)}`).join("")}));
  }
  // one line per fake quality that was measured; the current one drawn last (on top)
  const order = qs.filter(q => q !== Demo.quality).concat(qs.includes(Demo.quality) ? [Demo.quality] : []);
  order.forEach(q => {
    const cls = q === "crude" ? "crude" : "hq", ys = S.curves[q].rows.map(spec.val);
    const path = svgEl("path", {class: `line ${q === Demo.quality ? "hq" : cls}`, d: ys.map((v, i) => `${i ? "L" : "M"}${X(i / 10).toFixed(1)},${clampY(v).toFixed(1)}`).join("")});
    if(q !== Demo.quality){ path.setAttribute("stroke-dasharray", "6 4"); path.style.stroke = q === "high" ? "var(--series-hq)" : q === "crude" ? "var(--series-crude)" : "var(--ink-2)"; }
    else path.style.stroke = q === "crude" ? "var(--series-crude)" : q === "high" ? "var(--series-hq)" : "var(--ink-2)";
    svg.append(path);
    if(q === Demo.quality) ys.forEach((v, i) => { const d = svgEl("circle", {class: "dot", cx: X(i / 10), cy: clampY(v), r: 4}); d.style.fill = path.style.stroke; svg.append(d); });
  });
  // the attacker's current budget
  svg.append(svgEl("line", {class: "cursor", x1: X(S.budget), x2: X(S.budget), y1: t, y2: h - b}));
  // hover: crosshair + values (also reachable by keyboard: the budget slider moves the cursor)
  const hov = svgEl("g", {class: "hover", visibility: "hidden"}), tip = svgEl("g", {class: "tip"});
  hov.append(svgEl("line", {y1: t, y2: h - b}), tip);
  svg.append(hov);
  const hit = svgEl("rect", {x: l, y: t, width: w - l - r, height: h - t - b, fill: "transparent"});
  svg.append(hit);
  hit.addEventListener("mousemove", (e) => {
    const box = svg.getBoundingClientRect(), x = (e.clientX - box.left) * w / box.width;
    const i = Math.max(0, Math.min(10, Math.round((x - l) / (w - l - r) * 10)));
    hov.setAttribute("visibility", "visible");
    hov.firstChild.setAttribute("x1", X(i / 10)); hov.firstChild.setAttribute("x2", X(i / 10));
    tip.replaceChildren();
    const lines = [`budget ${(i / 10).toFixed(1)}`].concat(order.map(q => `${q}: ${spec.fmt(spec.val(S.curves[q].rows[i]))}`));
    const tw = 128, th = 16 * lines.length + 8, tx = X(i / 10) > w / 2 ? X(i / 10) - tw - 8 : X(i / 10) + 8;
    tip.append(svgEl("rect", {x: tx, y: t, width: tw, height: th, rx: 2}));
    lines.forEach((s, j) => tip.append(svgEl("text", {x: tx + 8, y: t + 17 + 16 * j}, s)));
  });
  hit.addEventListener("mouseleave", () => hov.setAttribute("visibility", "hidden"));
}

// ------------------------------------------------------------------ talking to the server
let busy = false;
async function tick(){
  if(!Demo.running || !Demo.token) return;
  try{
    const r = await fetch("/api/lab/live", {headers: Demo.hdr()});
    if(!r.ok) return;
    S.live = await r.json();
    showPublished(S.live.published);
    $("startQuiz").disabled = !(S.live.quiz_bank >= 3);
    $("startQuiz").title = S.live.quiz_bank >= 3 ? "" : "Needs about 15 seconds of swapping first";
    if(S.live.ready && !S.curves[Demo.quality] && !busy) refreshCurve();
    renderCards();
  }catch(e){ /* the frame loop already reports a lost connection */ }
}

async function runAttack(){
  if(!Demo.token || S.budget <= 0){ S.atk = null; Demo.attackImage = null; $("attackImg").removeAttribute("src"); $("attackWhat").textContent = "no attack"; renderCards(); return; }
  try{
    S.atk = await post("/api/lab/attack", {budget: S.budget, enabled: enabledAttacks()});
    $("attackImg").src = S.atk.image;
    const preview = new Image();
    preview.onload = () => {
      if(!Demo.running || !Demo.token) return;
      Demo.attackImage = preview; Demo.showScreens(preview);
    };
    preview.src = S.atk.image;
    $("attackWhat").textContent = S.atk.attack;
  }catch(e){ S.atk = null; $("attackWhat").textContent = e.message; }
  renderCards();
}

async function refreshCurve(){
  if(!Demo.token || busy) return;
  busy = true;
  try{
    const c = await post("/api/lab/curve", {enabled: enabledAttacks()});
    S.curves[c.quality] = c;
    drawCharts(); renderVerdict();
  }catch(e){ $("curveStatus").textContent = e.message; }
  busy = false;
}
const pushConfig = debounce(() => { if(Demo.token) post("/api/lab/config", {det_threshold: S.thr.det, hash_threshold: S.thr.hash, wm_step: S.step}).catch(() => {}); }, 250);

// ------------------------------------------------------------------ controls
$("detThr").oninput = (e) => { S.thr.det = +e.target.value; renderCards(); drawCharts(); pushConfig(); };
$("hashThr").oninput = (e) => { S.thr.hash = +e.target.value; renderCards(); drawCharts(); pushConfig(); };
$("wmStep").oninput = (e) => { S.step = +e.target.value; renderRates(); pushConfig(); curveSoon(); };
$("humanFlag").onclick = () => { S.humanDecision = S.humanDecision === true ? null : true; renderCards(); };
const curveSoon = debounce(() => { delete S.curves[Demo.quality]; refreshCurve(); }, 1500);   // new frames carry the new mark
const attackSoon = debounce(runAttack, 180);
function setBudget(v){
  S.budget = Math.round(v * 20) / 20;
  $("budget").value = S.budget;
  $("O-budget").textContent = S.budget.toFixed(2);
  $("attackbar").classList.toggle("active", S.budget > 0);
  if(storyAt === 2 && !$("story").hidden) $("storyKicker").textContent = `Step 3 of 4 \u00b7 attack budget ${S.budget.toFixed(2)}`;
  $("budgetText").textContent = S.budget > 0 ? `Attacking with: ${enabledAttacks().length ? enabledAttacks().length + " edits at once" : "nothing ticked"}. Every layer is re-checked on the latest fake frame.`
                                             : "Slide to apply the attacks below to the fake, all at once. Every layer is re-checked.";
  drawCharts(); attackSoon();
}
$("budget").oninput = (e) => setBudget(+e.target.value);
document.querySelectorAll("#attackbar input[data-a]").forEach(c => c.onchange = () => { setBudget(S.budget); delete S.curves[Demo.quality]; refreshCurve(); });
function setLayerOn(k, on){
  S.on[k] = on;
  document.querySelector(`.layer-on[data-k="${k}"]`).checked = on;
  renderCards(); drawCharts();
}
document.querySelectorAll(".layer-on").forEach(c => c.onchange = () => setLayerOn(c.dataset.k, c.checked));
document.querySelectorAll("#stack li[data-k]").forEach(li => {
  li.tabIndex = 0; li.setAttribute("role", "switch");
  const flip = () => { setLayerOn(li.dataset.k, !S.on[li.dataset.k]); li.setAttribute("aria-checked", String(S.on[li.dataset.k])); };
  li.onclick = flip; li.onkeydown = (e) => { if(e.key === " " || e.key === "Enter"){ e.preventDefault(); flip(); } };
  li.setAttribute("aria-checked", "true");
});
setInterval(() => { if(Demo.running && S.budget > 0) runAttack(); }, 2000);          // keep the attacked frame current
setInterval(() => { if(Demo.running && S.live && S.live.ready) refreshCurve(); }, 10000);

// ------------------------------------------------------------------ human literacy test
$("startQuiz").onclick = async () => {
  try{
    const r = await fetch("/api/lab/quiz", {headers: Demo.hdr()});
    const q = await r.json();
    if(!r.ok) throw new Error(q.error);
    const box = $("quiz"); box.replaceChildren();
    q.items.forEach((it, i) => {
      const card = el("div", "qitem"); card.dataset.id = it.id;
      const img = el("img"); img.src = it.image; img.alt = `test face ${i + 1}: real or synthetic?`;
      const seg = el("div", "seg"); seg.setAttribute("role", "radiogroup"); seg.setAttribute("aria-label", `face ${i + 1}`);
      for(const [v, label] of [["real", "Real"], ["synthetic", "Fake"]]){
        const l = el("label"), rb = el("input"); rb.type = "radio"; rb.name = it.id; rb.value = v;
        l.append(rb, el("span", "", label)); seg.append(l);
      }
      const sl = el("label", "slider"); sl.append(el("span", "", "How sure?"));
      const o = el("output", "mono", "75%"), rg = el("input"); rg.type = "range"; rg.min = 50; rg.max = 100; rg.step = 5; rg.value = 75;
      rg.setAttribute("aria-label", `confidence for face ${i + 1}`); rg.oninput = () => { o.textContent = rg.value + "%"; };
      sl.append(o, rg);
      card.append(img, seg, sl); box.append(card);
    });
    $("submitQuiz").hidden = false; $("gap").hidden = true;
  }catch(e){ $("quiz").replaceChildren(el("p", "empty-note", e.message)); }
};

$("submitQuiz").onclick = async () => {
  const answers = {};
  document.querySelectorAll("#quiz .qitem").forEach(c => {
    const g = c.querySelector("input[type=radio]:checked");
    answers[c.dataset.id] = {guess: g ? g.value : null, confidence: +c.querySelector("input[type=range]").value};
  });
  try{
    const s = await post("/api/lab/quiz", {answers});
    document.querySelectorAll("#quiz .qitem").forEach(c => {
      const row = s.rows.find(x => x.id === c.dataset.id); if(!row) return;
      c.classList.add(row.correct ? "right" : "wrong");
      c.append(el("span", "truth", (row.correct ? "Right: " : "Wrong: ") + (row.truth === "real" ? "real camera" : "synthetic")));
      c.querySelectorAll("input").forEach(i => i.disabled = true);
    });
    $("submitQuiz").hidden = true;
    S.quiz = {accuracy: s.accuracy, confidence: s.confidence, gap: s.gap};
    $("G-acc").textContent = `${s.accuracy}%`; $("G-conf").textContent = `${s.confidence}%`;
    $("G-gap").textContent = (s.gap > 0 ? "+" : "") + s.gap; $("G-gap").className = "value mono" + (s.gap > 0 ? " over" : "");
    $("gap").hidden = false;
    renderCards(); drawCharts();
  }catch(e){ $("quiz").prepend(el("p", "empty-note", e.message)); }
};

// ------------------------------------------------------------------ Story Mode (4 steps)
const STORY = [
  {title: "Make the fake", body: "Your face, swapped live with a consenting volunteer's photo, on an ordinary laptop. Every frame is stamped SYNTHETIC.",
   go(){ setBudget(0); const hq = document.querySelector('input[name="quality"][value="high"]');
         if(hq && !hq.checked){ hq.checked = true; hq.onchange(); } spot(document.querySelector(".stage")); }},
  {title: "Catch it", body: "Four safeguards check the fake: a detector, an invisible watermark, a hash blocklist, and you. On a clean fake, they hold.",
   go(){ LAYERS.forEach(k => setLayerOn(k, true)); setBudget(0); spot($("lab").querySelector(".layers")); }},
  {title: "Break the safeguards", body: "Now the attacker crops, compresses, resizes and flips one bit per pixel: everyday edits. Watch the layers fail as the budget rises.",
   go(){ ["jpeg", "resize", "crop", "lsb"].forEach(a => { document.querySelector(`#attackbar input[data-a="${a}"]`).checked = true; });
         spot($("lab").querySelector(".layers"), "start"); animateBudget(0.6); }},
  {title: "What actually protects us", body: "No single layer stays reliable, and even the stack depends on people. That is why the report asks for policy on top.",
   go(){ spot(document.querySelector(".verdict")); $("policy").classList.add("glow"); }},
];

function spot(node, block){
  document.querySelectorAll(".spot").forEach(n => n.classList.remove("spot"));
  $("policy").classList.remove("glow");
  if(!node) return;
  node.classList.add("spot");
  node.scrollIntoView({behavior: REDUCED ? "auto" : "smooth", block: block || "center"});
}
function animateBudget(to){
  const from = S.budget, t0 = performance.now(), dur = REDUCED ? 0 : 2400;
  const step = (t) => { const k = dur ? Math.min(1, (t - t0) / dur) : 1; setBudget(from + (to - from) * k); if(k < 1 && storyAt === 2) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
function showStory(i){
  storyAt = Math.max(0, Math.min(STORY.length - 1, i));
  const s = STORY[storyAt];
  $("storyKicker").textContent = `Step ${storyAt + 1} of ${STORY.length}`;
  $("storyTitle").textContent = s.title; $("storyBody").textContent = s.body;
  [...$("storySteps").children].forEach((li, j) => li.className = j < storyAt ? "done" : j === storyAt ? "now" : "");
  $("storyBack").disabled = storyAt === 0;
  $("storyNext").textContent = storyAt === STORY.length - 1 ? "Finish" : "Next";
  s.go();
}
function openStory(){ $("story").hidden = false; document.body.classList.add("story-on"); showStory(0); $("storyNext").focus(); }
function closeStory(){ $("story").hidden = true; document.body.classList.remove("story-on"); spot(null); $("storyBtn").focus(); }
$("storyBtn").onclick = openStory;
$("storyNext").onclick = () => storyAt === STORY.length - 1 ? closeStory() : showStory(storyAt + 1);
$("storyBack").onclick = () => showStory(storyAt - 1);
$("storyExit").onclick = closeStory;
document.addEventListener("keydown", (e) => { if(e.key === "Escape" && !$("story").hidden) closeStory(); });

// ------------------------------------------------------------------ Stop: forget everything
function clear(){
  Object.assign(S, {live: null, atk: null, curves: {}, quiz: null, humanDecision: null, thr: {det: 0.5, hash: 10}, step: 28});
  $("detThr").value = 0.5; $("hashThr").value = 10; $("wmStep").value = 28;
  setBudget(0);
  LAYERS.forEach(k => setLayer(k, {value: "–", state: "", label: k === "literacy" ? "untested" : "waiting", reason: "", meter: 0}));
  $("R-literacy").textContent = "Take the real-or-fake test below. Until then, people are counted at chance (50%).";
  ["FP-det", "FN-det", "FP-hash", "FN-hash", "PSNR"].forEach(id => $(id).textContent = "–"); $("PSNRnote").textContent = "";
  $("quiz").replaceChildren(); $("submitQuiz").hidden = true; $("gap").hidden = true; $("startQuiz").disabled = true;
  $("verdictRate").textContent = "";
  renderCards(); drawCharts();
}
Demo.onStop.push(clear);
Demo.onQuality = () => { renderCards(); drawCharts(); if(!S.curves[Demo.quality]) setTimeout(refreshCurve, 2500); };   // Stage 3: crude vs HQ
Demo.lab = {state: S, setBudget, setLayerOn, showStory, openStory, closeStory, refreshCurve};

fetch("/api/lab/published").then(r => r.json()).then(p => { showPublished(p); renderCards(); }).catch(() => {});
drawCharts(); renderCards();
setInterval(tick, 1000);
})();
