// Copyright (C) 2026 Victoria Yefymenko
// SPDX-License-Identifier: AGPL-3.0-or-later
// Author: Victoria Yefymenko - ENGL 119 Section 003
//
// The stage: camera, consent, reference photo, Start/Stop, Booth Mode.
//  1. the consent box must be ticked before the camera or the photo upload can be used
//     (the server checks consent too: no token, no frames);
//  2. Start: grab a webcam frame, mirror it, shrink it to 480 px wide, JPEG it, POST it to
//     the local server (127.0.0.1) and draw the deepfake it returns on the right;
//  3. Stop: camera off, and the server forgets the reference photo, frames and token.
// Only ONE frame is "in flight" at a time: a slow server means fewer frames, never a backlog.
// The Safeguard Lab lives in lab.js and talks to this file through window.Demo.
// Open the page with ?debug=1 to see the developer overlay (landmarks, mask edge, head pose).
const $ = (id) => document.getElementById(id);
const SEND_W = 480, JPEG_Q = 0.8;
const DEBUG = new URLSearchParams(location.search).get("debug") === "1";

// Shared state, read by lab.js. `quality` is the fake's quality (crude / standard / high).
const Demo = window.Demo = {
  token: null, running: false, refLoaded: false, quality: "high", fps: 0,
  hdr(){ return {"X-Consent-Token": this.token}; },
  onStop: [],                       // lab.js adds its "forget everything" handlers here
};

const live = $("live"), out = $("out"), cap = document.createElement("canvas");
let stream = null, loopId = 0;

const status = (msg) => { $("status").textContent = msg || ""; };
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
function chip(id, text, on){ const c = $(id); c.textContent = text; c.className = "chip " + (on ? "on" : "off"); }

async function checkStatus(){
  try{
    const s = await (await fetch("/api/status")).json();
    if(!s.ready){ chip("serverChip", "setup needed", false); status(s.error || "Face tracker not ready."); return false; }
    chip("serverChip", "local server ready", true); return true;
  }catch(e){ chip("serverChip", "server offline", false); status("The local server is not running: start it with python app.py"); return false; }
}

// The server refuses a token without these explicit answers (see simulator/app.py).
async function ensureToken(){
  if(Demo.token) return Demo.token;
  const r = await fetch("/api/consent", {method: "POST", headers: {"Content-Type": "application/json"},
                                         body: JSON.stringify({adult: true, consent: true})});
  Demo.token = (await r.json()).token;
  if(!Demo.token) throw new Error("consent was not accepted");
  chip("consentChip", "consent given", true);
  return Demo.token;
}

$("agree").onchange = () => {
  const ok = $("agree").checked;
  $("toggle").disabled = !ok && !Demo.running;
  $("refFile").disabled = !ok;
  $("uploadBtn").setAttribute("aria-disabled", String(!ok));
  if(!Demo.token) chip("consentChip", ok ? "consent ticked" : "no consent", ok);
  if(ok && !Demo.running) status("Press Start to turn the camera on, then choose a reference photo.");
};

$("refFile").onchange = async (e) => {
  const f = e.target.files[0]; if(!f) return;
  try{
    await ensureToken();
    status("Reading the reference photo...");
    const r = await fetch("/api/reference", {method: "POST", body: f, headers: Demo.hdr()});
    const j = await r.json();
    Demo.refLoaded = r.ok;
    $("uploadBtn").classList.toggle("done", r.ok);
    $("uploadText").textContent = r.ok ? "Photo loaded" : "Reference photo";
    status(r.ok ? "Reference photo loaded." + (Demo.running ? "" : " Press Start.") : (j.error || "Could not use that photo."));
  }catch(err){ status("Upload failed: " + err.message); }
};

$("toggle").onclick = () => Demo.running ? stop() : start();

// Fake quality (crude / standard / high): the Lab tests its safeguards against each one.
document.querySelectorAll('input[name="quality"]').forEach(r => r.onchange = () => {
  Demo.quality = r.value;
  if(Demo.onQuality) Demo.onQuality();
});

// Booth Mode: bigger type, technical settings hidden. Remembered only for this tab.
$("boothMode").onchange = () => document.body.classList.toggle("booth", $("boothMode").checked);

async function start(){
  if(!$("agree").checked) return;
  try{
    await ensureToken();
    stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}, facingMode: "user"}, audio: false});
    live.srcObject = stream; await live.play();
    $("livePh").hidden = true; $("livePanel").classList.add("on");
    if(!(await checkStatus())) return;
    Demo.running = true; $("toggle").textContent = "Stop"; $("toggle").className = "stop";
    status(Demo.refLoaded ? "Running." : "Now choose a reference photo (consenting adult).");
    loop();
  }catch(e){ status("Camera unavailable: " + e.message + ". Allow the camera for this page, and close other apps using it."); }
}

// Stop = camera off AND forget everything on the server (photo, identity, lab data, token).
async function stop(){
  Demo.running = false; loopId++;
  try{ if(Demo.token) await fetch("/api/session/end", {method: "POST", headers: Demo.hdr()}); }catch(e){}
  if(stream) stream.getTracks().forEach(t => t.stop());
  stream = null; Demo.token = null; Demo.refLoaded = false;
  live.srcObject = null; $("livePh").hidden = false; $("outPh").hidden = false;
  $("livePanel").classList.remove("on"); $("outPanel").classList.remove("on");
  out.getContext("2d").clearRect(0, 0, out.width, out.height);
  $("refFile").value = ""; $("stats").textContent = "";
  $("uploadBtn").classList.remove("done"); $("uploadText").textContent = "Reference photo";
  $("toggle").textContent = "Start"; $("toggle").className = "primary";
  $("agree").checked = false; $("agree").onchange();
  chip("consentChip", "no consent", false);
  Demo.onStop.forEach(f => f());
  status("Stopped. The reference photo and every safeguard result were forgotten.");
}
Demo.stop = stop;

function params(){
  const q = new URLSearchParams({mode: "swap", backend: "hq", enh: Demo.quality === "high" ? "1" : "0",
                                 enh_model: "gfpgan", quality: Demo.quality});
  if(DEBUG) q.set("debug", "1");
  return q.toString();
}

async function loop(){
  // Each start gets a new id; a loop still waiting for a reply after Stop sees the id
  // changed and quits, so two loops never run at once.
  const me = ++loopId;
  let last = performance.now();
  while(Demo.running && me === loopId){
    const w = SEND_W, h = Math.round(live.videoHeight * w / live.videoWidth) || 360;
    if(cap.width !== w || cap.height !== h){ cap.width = out.width = w; cap.height = out.height = h; }
    const c = cap.getContext("2d");
    c.save(); c.translate(w, 0); c.scale(-1, 1); c.drawImage(live, 0, 0, w, h); c.restore();   // mirror, like the left panel
    const blob = await new Promise(r => cap.toBlob(r, "image/jpeg", JPEG_Q));
    try{
      const r = await fetch("/api/frame?" + params(), {method: "POST", body: blob, headers: Demo.hdr()});
      if(me !== loopId) break;
      if(!r.ok){ status((await r.json()).error || "Server error."); await sleep(800); continue; }
      const face = r.headers.get("X-Face") === "1";
      const used = r.headers.get("X-Backend") || "fast", note = r.headers.get("X-HQ-Note") || "";
      const bmp = await createImageBitmap(await r.blob());
      if(me !== loopId) break;
      out.getContext("2d").drawImage(bmp, 0, 0);
      $("outPh").hidden = true;
      $("outPanel").classList.toggle("on", Demo.refLoaded && face);
      const now = performance.now();
      Demo.fps = Demo.fps ? Demo.fps * 0.9 + 100 / (now - last) : 1000 / (now - last); last = now;
      $("stats").textContent = `${Demo.fps.toFixed(0)} fps` + (used === "hq" ? "" : " · basic swap");
      if(!Demo.refLoaded) status("Choose a reference photo (consenting adult) to see the swap.");
      else if(!face) status("No face found: look at the camera, with even light on your face.");
      else status(used === "hq" ? (note || "Running: scroll down to test the safeguards.") : (note || "HQ swap not available; showing the basic swap."));
    }catch(e){ status("Lost connection to the local server."); await sleep(1000); }
  }
}

window.addEventListener("beforeunload", () => { Demo.running = false; });
checkStatus();
