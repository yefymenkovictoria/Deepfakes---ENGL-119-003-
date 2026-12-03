// Copyright (C) 2026 Victoria Yefymenko
// SPDX-License-Identifier: AGPL-3.0-or-later
// Author: Victoria Yefymenko - ENGL 119 Section 003
//
// Browser side of the two-panel demo:
//  1. the consent box must be ticked before the camera or the photo upload can be used
//     (the server checks consent too: no token, no frames);
//  2. Start: grab a webcam frame, mirror it, shrink it to 480 px wide, JPEG it, POST it to
//     the local server (127.0.0.1) and draw the deepfake it returns on the right;
//  3. Stop: camera off, and the server forgets the reference photo and the consent token.
// Only ONE frame is "in flight" at a time: a slow server means fewer frames, never a backlog.
// Open the page with ?debug=1 to see the developer overlay (landmarks, mask edge, head pose).
const $ = (id) => document.getElementById(id);
const SEND_W = 480, JPEG_Q = 0.8;
// Fixed settings: face swap, HQ backend (falls back to the classical one if HQ is not
// installed), GFPGAN enhancer on. There are deliberately no sliders or mode switches.
const SETTINGS = {mode: "swap", backend: "hq", enh: "1", enh_model: "gfpgan"};
const DEBUG = new URLSearchParams(location.search).get("debug") === "1";

const live = $("live"), out = $("out"), cap = document.createElement("canvas");
let token = null, stream = null, running = false, loopId = 0, refLoaded = false;

const setPill = (text, cls) => { $("pill").textContent = text; $("pill").className = "pill " + (cls || ""); };
const status = (msg) => { $("status").textContent = msg || ""; };
const hdr = () => ({"X-Consent-Token": token});
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

async function checkStatus(){
  try{
    const s = await (await fetch("/api/status")).json();
    if(!s.ready){ setPill("setup needed", "bad"); status(s.error || "Face tracker not ready."); return false; }
    setPill("ready", "ok"); return true;
  }catch(e){ setPill("offline", "bad"); status("The local server is not running."); return false; }
}

// The server refuses a token without these explicit answers (see simulator/app.py).
async function ensureToken(){
  if(token) return token;
  const r = await fetch("/api/consent", {method: "POST", headers: {"Content-Type": "application/json"},
                                         body: JSON.stringify({adult: true, consent: true})});
  token = (await r.json()).token;
  if(!token) throw new Error("consent was not accepted");
  return token;
}

$("agree").onchange = () => {
  const ok = $("agree").checked;
  $("toggle").disabled = !ok && !running;
  $("refFile").disabled = !ok;
  $("uploadBtn").setAttribute("aria-disabled", String(!ok));
};

$("refFile").onchange = async (e) => {
  const f = e.target.files[0]; if(!f) return;
  try{
    await ensureToken();
    status("Reading the reference photo...");
    const r = await fetch("/api/reference", {method: "POST", body: f, headers: hdr()});
    const j = await r.json();
    refLoaded = r.ok;
    status(r.ok ? "Reference photo loaded." + (running ? "" : " Press Start.") : (j.error || "Could not use that photo."));
  }catch(err){ status("Upload failed: " + err.message); }
};

$("toggle").onclick = () => running ? stop() : start();

async function start(){
  if(!$("agree").checked) return;
  try{
    await ensureToken();
    stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}, facingMode: "user"}, audio: false});
    live.srcObject = stream; await live.play();
    $("livePh").hidden = true;
    if(!(await checkStatus())) return;
    running = true; $("toggle").textContent = "Stop"; $("toggle").classList.add("stop");
    if(!refLoaded) status("Now choose a reference photo (consenting adult).");
    loop();
  }catch(e){ status("Camera unavailable: " + e.message); }
}

// Stop = camera off AND forget everything on the server (reference photo, identity, token).
async function stop(){
  running = false; loopId++;
  try{ if(token) await fetch("/api/session/end", {method: "POST", headers: hdr()}); }catch(e){}
  if(stream) stream.getTracks().forEach(t => t.stop());
  stream = null; token = null; refLoaded = false;
  live.srcObject = null; $("livePh").hidden = false; $("outPh").hidden = false;
  out.getContext("2d").clearRect(0, 0, out.width, out.height);
  $("refFile").value = ""; $("stats").textContent = "";
  $("toggle").textContent = "Start"; $("toggle").classList.remove("stop");
  $("agree").checked = false; $("agree").onchange();
  status("Stopped. The reference photo was forgotten.");
}

function params(){
  const q = new URLSearchParams(SETTINGS);
  if(DEBUG) q.set("debug", "1");
  return q.toString();
}

async function loop(){
  // Each start gets a new id; a loop still waiting for a reply after Stop sees the id
  // changed and quits, so two loops never run at once.
  const me = ++loopId;
  let fps = 0, last = performance.now();
  while(running && me === loopId){
    const w = SEND_W, h = Math.round(live.videoHeight * w / live.videoWidth) || 360;
    if(cap.width !== w || cap.height !== h){ cap.width = out.width = w; cap.height = out.height = h; }
    const c = cap.getContext("2d");
    c.save(); c.translate(w, 0); c.scale(-1, 1); c.drawImage(live, 0, 0, w, h); c.restore();   // mirror, like the left panel
    const blob = await new Promise(r => cap.toBlob(r, "image/jpeg", JPEG_Q));
    try{
      const r = await fetch("/api/frame?" + params(), {method: "POST", body: blob, headers: hdr()});
      if(me !== loopId) break;
      if(!r.ok){ status((await r.json()).error || "Server error."); await sleep(800); continue; }
      const face = r.headers.get("X-Face") === "1";
      const used = r.headers.get("X-Backend") || "fast", note = r.headers.get("X-HQ-Note") || "";
      const bmp = await createImageBitmap(await r.blob());
      if(me !== loopId) break;
      out.getContext("2d").drawImage(bmp, 0, 0); $("outPh").hidden = true;
      const now = performance.now(); fps = fps ? fps * 0.9 + 100 / (now - last) : 1000 / (now - last); last = now;
      $("stats").textContent = `· ${fps.toFixed(0)} fps` + (used === "hq" ? "" : " · basic swap");
      if(!refLoaded) status("Choose a reference photo (consenting adult) to see the swap.");
      else if(!face) status("No face found: look at the camera, with even light on your face.");
      else status(used === "hq" ? note : (note || "HQ swap not available; showing the basic swap."));
    }catch(e){ status("Lost connection to the local server."); await sleep(1000); }
  }
}

// ======================================================================================
// Safeguards area (below the two panels). Every number shown here is DEMO-MEASURED on this
// laptop and labelled so; the grey "published" lines are quoted from the literature, with
// their source, and appear as tooltips on every measured cell. Nothing is stored.
// ======================================================================================
const NAMES = {detection: "Detection", watermark: "Watermark", hash: "Perceptual hash", literacy: "Human literacy"};
let PUB = {};                     // published figures, sent by the server (safeguards.PUBLISHED)
let labTimer = 0;

// Build an element safely (text only, never HTML from the server).
function el(tag, cls, text, title){
  const e = document.createElement(tag);
  if(cls) e.className = cls;
  if(text !== undefined) e.textContent = text;
  if(title) e.title = title;
  return e;
}
const demoTag = () => el("span", "tag demo", "demo-measured");

function showPublished(pub){
  PUB = pub || PUB;
  document.querySelectorAll(".pub[data-k]").forEach(p => {
    p.textContent = "Published: " + (PUB[p.dataset.k] || "");
  });
}

function setCard(k, big, sub, ok){
  $("v-" + k).textContent = big;
  $("d-" + k).textContent = sub || "";
  $("c-" + k).className = "card " + (ok === undefined ? "" : ok ? "ok" : "bad");
}

function labButtons(on){
  ["runAttack", "runGrid", "startQuiz"].forEach(id => $(id).disabled = !on);
}

// Poll the live checks about once a second while the demo runs.
async function labTick(){
  if(!running || !token){ labButtons(false); return; }
  try{
    const r = await fetch("/api/lab/live", {headers: hdr()});
    if(!r.ok) return;
    const s = await r.json();
    showPublished(s.published);
    labButtons(s.ready);
    if(!s.ready) return;
    const d = s.results.detection, w = s.results.watermark, h = s.results.hash;
    setCard("detection", `${Math.round(100 * d.score)}%`, `likely synthetic (${d.works ? "flagged" : "not flagged"}); ` +
            `calibrated on ${s.calibrated_on} real frames`, d.works);
    setCard("watermark", `${Math.round(100 * w.score)}%`, `bits recovered (${w.works ? "mark found" : "mark lost"})`, w.works);
    const match = h.score <= Number($("thr").value);     // the slider decides, live
    setCard("hash", `${h.score} / 64`, `bits from the blocklist (${match ? "match" : "no match"} at ` +
            `threshold ${$("thr").value}; the list holds this session's clean fakes)`, match);
  }catch(e){ /* the frame loop already reports a lost connection */ }
}

$("thr").oninput = () => { $("thrV").textContent = $("thr").value; };

// Attack settings from the page: only ticked attacks, with their strengths.
function attackSettings(all){
  const out = {};
  document.querySelectorAll("#attacks input[data-a]").forEach(cb => {
    const v = document.querySelector(`#attacks input[data-v="${cb.dataset.a}"]`);
    if(all || cb.checked) out[cb.dataset.a] = v ? Number(v.value) : 1;
  });
  return out;
}

async function labPost(url, body){
  const r = await fetch(url, {method: "POST", headers: {...hdr(), "Content-Type": "application/json"},
                              body: JSON.stringify(body || {})});
  const j = await r.json();
  if(!r.ok) throw new Error(j.error || "server error");
  return j;
}

// One table cell: the measured value, a "demo-measured" tag, the published figure as tooltip.
function measuredCell(k, res){
  const td = el("td", res.works ? "ok" : "bad", "", PUB[k] ? "Published: " + PUB[k] : "");
  let txt;
  if(k === "detection") txt = `${Math.round(100 * res.score)}% likely synthetic`;
  else if(k === "watermark") txt = `${res.works ? "recovered" : "not recovered"} (${Math.round(100 * res.score)}% bits)`;
  else txt = `distance ${res.score} vs threshold ${$("thr").value} (${res.works ? "match" : "no match"})`;
  td.append(el("div", "", txt), demoTag());
  return td;
}

$("runAttack").onclick = async () => {
  const settings = attackSettings(false);
  $("runAttack").disabled = true;
  try{
    const r = await labPost("/api/lab/attack", {settings, threshold: Number($("thr").value)});
    showPublished(r.published);
    $("attackImg").src = r.image;                      // still carries the SYNTHETIC badge
    const t = $("attackTable"); t.replaceChildren();
    const head = el("tr"); ["Safeguard", "Clean fake", "After: " + r.attack].forEach(x => head.append(el("th", "", x)));
    t.append(head);
    for(const k of ["detection", "watermark", "hash"]){
      const tr = el("tr"); tr.append(el("th", "", NAMES[k]), measuredCell(k, r.clean[k]), measuredCell(k, r.attacked[k]));
      t.append(tr);
    }
    $("attackLines").replaceChildren(...r.lines.map(x => el("li", "", x)));
    $("attackOut").hidden = false;
  }catch(e){ status("Attack panel: " + e.message); }
  $("runAttack").disabled = false;
};

$("runGrid").onclick = async () => {
  $("runGrid").disabled = true;
  try{
    const g = await labPost("/api/lab/grid", {settings: attackSettings(true), threshold: Number($("thr").value)});
    showPublished(g.published);
    const t = $("grid"); t.replaceChildren();
    const head = el("tr"); head.append(el("th", "", "Safeguard ↓ / edit →"));
    g.columns.forEach(c => head.append(el("th", "", g.labels[c])));
    t.append(head);
    for(const k of ["detection", "watermark", "hash"]){
      const tr = el("tr"); tr.append(el("th", "", NAMES[k]));
      g.rows[k].forEach(c => tr.append(el("td", c.works ? "ok" : "bad", c.works ? "✓" : "✗",
        `demo-measured: ${c.detail}` + (PUB[k] ? `\nPublished: ${PUB[k]}` : ""))));
      t.append(tr);
    }
    // Human literacy does not depend on the edit: one cell across, from this visitor's quiz.
    const tr = el("tr"); tr.append(el("th", "", NAMES.literacy));
    const q = g.quiz;
    const td = el("td", q ? (q.gap > 0 ? "bad" : "ok") : "", q ? `quiz: ${q.accuracy}% correct, ${q.confidence}% ` +
      `confident (gap ${q.gap > 0 ? "+" : ""}${q.gap})` : "take the quiz below", PUB.literacy ? "Published: " + PUB.literacy : "");
    td.colSpan = g.columns.length; tr.append(td); t.append(tr);
    $("takeaway").textContent = g.takeaway;
    $("gridOut").hidden = false;
  }catch(e){ status("Summary grid: " + e.message); }
  $("runGrid").disabled = false;
};

$("startQuiz").onclick = async () => {
  try{
    const r = await fetch("/api/lab/quiz", {headers: hdr()});
    const q = await r.json();
    if(!r.ok) throw new Error(q.error);
    const box = $("quiz"); box.replaceChildren();
    q.items.forEach((it, i) => {
      const card = el("div", "qitem"); card.dataset.id = it.id;
      const img = el("img"); img.src = it.image; img.alt = `quiz face ${i + 1}`;
      const pick = el("div", "pick");
      for(const v of ["real", "synthetic"]){
        const l = el("label"); const rb = el("input"); rb.type = "radio"; rb.name = it.id; rb.value = v;
        l.append(rb, " " + v); pick.append(l);
      }
      const conf = el("label", "conf", "How sure? ");
      const rng = el("input"); rng.type = "range"; rng.min = 50; rng.max = 100; rng.step = 5; rng.value = 75;
      const out = el("span", "", "75%"); rng.oninput = () => { out.textContent = rng.value + "%"; };
      conf.append(rng, out);
      card.append(img, pick, conf); box.append(card);
    });
    box.hidden = false; $("submitQuiz").hidden = false; $("quizOut").textContent = "";
  }catch(e){ $("quizOut").textContent = e.message; }
};

$("submitQuiz").onclick = async () => {
  const answers = {};
  document.querySelectorAll("#quiz .qitem").forEach(c => {
    const g = c.querySelector("input[type=radio]:checked");
    answers[c.dataset.id] = {guess: g ? g.value : null, confidence: Number(c.querySelector("input[type=range]").value)};
  });
  try{
    const s = await labPost("/api/lab/quiz", {answers});
    document.querySelectorAll("#quiz .qitem").forEach(c => {
      const row = s.rows.find(x => x.id === c.dataset.id);
      if(row){ c.classList.add(row.correct ? "ok" : "bad"); c.append(el("div", "truth", "It was " + row.truth)); }
    });
    $("submitQuiz").hidden = true;
    const msg = `Demo-measured: ${s.accuracy}% correct, ${s.confidence}% confident on average` +
      (s.gap > 0 ? ` (overconfident by ${s.gap} points).` : ".");
    $("quizOut").textContent = msg;
    setCard("literacy", `${s.accuracy}%`, `correct; you were ${s.confidence}% sure (gap ${s.gap > 0 ? "+" : ""}${s.gap})`, s.gap <= 0);
  }catch(e){ $("quizOut").textContent = e.message; }
};

// Clear every safeguard result (on Stop: the server has forgotten them too).
function labClear(){
  ["detection", "watermark", "hash", "literacy"].forEach(k => setCard(k, "–", ""));
  $("d-literacy").textContent = "Take the quiz below.";
  $("attackOut").hidden = true; $("gridOut").hidden = true; $("quiz").hidden = true;
  $("quiz").replaceChildren(); $("submitQuiz").hidden = true; $("quizOut").textContent = "";
  labButtons(false);
}
const _stop = stop;
stop = async function(){ await _stop(); labClear(); };

showPublished();
labTimer = setInterval(labTick, 1000);
window.addEventListener("beforeunload", () => { running = false; clearInterval(labTimer); });
checkStatus();
// Published figures are known before any session starts (shown in the grey boxes).
fetch("/api/lab/published").then(r => r.json()).then(showPublished).catch(() => {});
