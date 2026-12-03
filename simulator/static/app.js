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

window.addEventListener("beforeunload", () => { running = false; });
checkStatus();
