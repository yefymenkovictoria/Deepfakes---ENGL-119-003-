// Copyright (C) 2026 Victoria Yefymenko
// SPDX-License-Identifier: AGPL-3.0-or-later
// Author: Victoria Yefymenko - ENGL 119 Section 003
//
// The Safeguard Lab (below the stage). Polls the live checks about once a second and
// shows each layer's value, a status chip (holding / degraded / failed) and a plain reason.
// Every number here is DEMO-MEASURED; the grey "published" lines are quoted from the
// literature (sent by the server from safeguards.PUBLISHED) and never mixed with them.
// Nothing is stored: Stop clears the page and the server forgets everything.
(() => {
const $ = (id) => document.getElementById(id);
const LAYERS = ["detection", "watermark", "hash", "literacy"];
let PUB = {};

// Short citation + finding for the tooltips and the published lines.
function showPublished(pub){
  if(pub) PUB = pub;
  document.querySelectorAll(".published[data-k]").forEach(p => {
    const t = (PUB[p.dataset.k] || "").replaceAll("->", "\u2192");
    const i = t.indexOf(":");
    p.replaceChildren();
    if(i < 0){ p.textContent = t; return; }
    const cite = document.createElement("cite"); cite.textContent = t.slice(0, i);
    p.append(cite, " " + t.slice(i + 1).trim());
  });
}

// One layer's card. state: "holding" | "degraded" | "failed" | other (neutral text).
function setLayer(k, {value, unit, state, label, reason, meter}){
  const v = $("V-" + k);
  v.replaceChildren(document.createTextNode(value));
  if(unit){ const s = document.createElement("small"); s.textContent = unit; v.append(s); }
  const chip = $("S-" + k), prev = chip.dataset.state;
  chip.textContent = label || state;
  chip.className = "state " + state + (prev && prev !== state ? " flash" : "");
  chip.dataset.state = state;
  chip.dataset.tip = "Published: " + (PUB[k] || "");
  $("R-" + k).textContent = reason || "";
  $("L-" + k).classList.toggle("failed", state === "failed");
  if(meter !== undefined) $("M-" + k).style.width = Math.max(0, Math.min(100, meter)) + "%";
}

async function tick(){
  if(!Demo.running || !Demo.token) return;
  try{
    const r = await fetch("/api/lab/live", {headers: Demo.hdr()});
    if(!r.ok) return;
    const s = await r.json();
    showPublished(s.published);
    if(!s.ready) return;
    render(s.results);
  }catch(e){ /* the frame loop already reports a lost connection */ }
}

function render(res){
  const d = res.detection, w = res.watermark, h = res.hash;
  const dp = Math.round(100 * d.score);
  setLayer("detection", {value: dp, unit: "%", meter: dp,
    state: d.works ? (d.score >= 0.65 ? "holding" : "degraded") : "failed",
    reason: d.works ? "Flags this frame as likely synthetic." : "Scores this fake below its threshold: it looks real to the detector."});
  const wp = Math.round(100 * w.score);
  setLayer("watermark", {value: wp, unit: "% bits", meter: (w.score - 0.5) * 200,
    state: w.score >= 0.98 ? "holding" : w.works ? "degraded" : "failed",
    reason: w.works ? "The hidden 32-bit mark reads back from the frame." : "Too many bits flipped: the mark can no longer be read."});
  setLayer("hash", {value: h.score, unit: "/ 64 bits", meter: 100 - h.score * 100 / 32,
    state: h.works ? (h.score <= 5 ? "holding" : "degraded") : "failed",
    reason: h.works ? "Close enough to a blocklisted fake to be matched." : "Too far from every blocklisted fake: it would be re-posted."});
}

function clear(){
  LAYERS.forEach(k => { setLayer(k, {value: "–", state: "", label: k === "literacy" ? "untested" : "waiting", reason: "", meter: 0}); });
  $("R-literacy").textContent = "Take the real-or-fake test below.";
}

Demo.onStop.push(clear);
Demo.lab = {setLayer, showPublished, get PUB(){ return PUB; }};
fetch("/api/lab/published").then(r => r.json()).then(showPublished).catch(() => {});
setInterval(tick, 1000);
})();
