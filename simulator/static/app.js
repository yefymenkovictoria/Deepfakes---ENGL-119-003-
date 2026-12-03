// Copyright (C) 2026 Victoria Yefymenko
// SPDX-License-Identifier: AGPL-3.0-or-later
// Author: Victoria Yefymenko - ENGL 119 Section 003
// Browser side of the demo:
//  1. ask for consent, then for the webcam;
//  2. grab a frame, mirror it (people expect a mirror), shrink it to 480 px wide, JPEG it;
//  3. POST it to the local server (127.0.0.1) and draw the synthetic frame that comes back.
// Only ONE frame is "in flight" at a time: if the server is slow we simply send fewer
// frames, instead of queueing up a backlog that would make the video lag further and further behind.
const $ = (id) => document.getElementById(id);
const SEND_W = 480, JPEG_Q = 0.8;
const sliders = ["smile","brow","eyes","jaw","nose","lips","smooth","strength","enh_blend"];
const defaults = Object.fromEntries(sliders.map(s => [s, $(s).value]));
let token = null, mode = "forge", compare = false, running = false, stream = null;
let backend = "fast";                       // swap backend: "fast" (classical) or "hq" (InsightFace, optional)
const fpsBy = {fast: 0, hq: 0};             // fps measured separately for each backend
const video = document.createElement("video"); video.playsInline = true; video.muted = true;
const cap = document.createElement("canvas");
const out = $("out"), orig = $("orig");

function setPill(text, cls){ $("pill").textContent = text; $("pill").className = "pill " + (cls||""); }
function notice(msg){ const n = $("notice"); n.hidden = !msg; n.textContent = msg || ""; }
const hdr = () => ({ "X-Consent-Token": token });

async function checkStatus(){
  const s = await (await fetch("/api/status")).json();
  if(!s.ready){ setPill("setup needed","bad"); notice(s.error || "Face tracker not ready."); }
  else setPill("ready","ok");
  return s.ready;
}

$("agree").onchange = () => $("start").disabled = !$("agree").checked;
$("start").onclick = async () => {
  try{
    // The server refuses to issue a token without these explicit answers (see simulator/app.py).
    const r = await fetch("/api/consent",{method:"POST", headers:{"Content-Type":"application/json"},
                                          body: JSON.stringify({adult:true, consent:true})});
    token = (await r.json()).token;
    if(!token) throw new Error("consent was not accepted");
    stream = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720},facingMode:"user"},audio:false});
    video.srcObject = stream; await video.play();
    $("gate").classList.add("hide");
    if(await checkStatus()){ running = true; loop(); }
  }catch(e){ notice("Camera unavailable: " + e.message); }
};

function params(){
  const q = new URLSearchParams({mode, backend, enh: $("enh").checked ? "1" : "0", enh_model: $("enh_model").value});
  sliders.forEach(s => q.set(s, $(s).value));
  if (new URLSearchParams(location.search).get("debug") === "1") q.set("debug", "1");   // developer overlay
  return q.toString();
}

let fps = 0, last = performance.now(), loopId = 0;
async function loop(){
  // Each start gets a new id; an older loop that was mid-request when "Next visitor"
  // was pressed sees the id changed and quits, so two loops never run at once.
  const me = ++loopId;
  while(running && me === loopId){
    const w = SEND_W, h = Math.round(video.videoHeight * w / video.videoWidth) || 360;
    if(cap.width !== w){ cap.width = w; cap.height = h; out.width = orig.width = w; out.height = orig.height = h; }
    const c = cap.getContext("2d");
    c.save(); c.translate(w,0); c.scale(-1,1); c.drawImage(video,0,0,w,h); c.restore();   // mirror, like a real mirror
    if(compare) orig.getContext("2d").drawImage(cap,0,0);
    const blob = await new Promise(r => cap.toBlob(r,"image/jpeg",JPEG_Q));
    try{
      const r = await fetch("/api/frame?"+params(), {method:"POST", body:blob, headers:hdr()});
      if(!r.ok){ notice((await r.json()).error || "server error"); await sleep(800); continue; }
      const face = r.headers.get("X-Face")==="1", ms = r.headers.get("X-Process-Ms");
      // The server says which backend REALLY ran: if HQ is loading or missing it falls back to Fast.
      const used = r.headers.get("X-Backend") || "fast", hqNote = r.headers.get("X-HQ-Note") || "";
      const bmp = await createImageBitmap(await r.blob());
      out.getContext("2d").drawImage(bmp,0,0);
      const now = performance.now(), inst = 1000/(now-last); last = now;
      fps = fps*0.9 + inst*0.1;
      if(mode==="swap") fpsBy[used] = fpsBy[used] ? fpsBy[used]*0.9 + inst*0.1 : inst;
      const label = mode==="swap" ? (used==="hq" ? " · HQ" : " · Fast") : "";
      $("stats").textContent = `${fps.toFixed(0)} fps · ${ms} ms${label}`;
      $("fpsByBackend").textContent = `Fast: ${fpsBy.fast ? fpsBy.fast.toFixed(0) : "–"} fps · HQ: ${fpsBy.hq ? fpsBy.hq.toFixed(0) : "–"} fps`;
      $("hqNote").textContent = backend==="hq" ? (hqNote || (used==="hq" ? "HQ swap running" : "")) : "";
      notice(face ? "" : "No face found - look at the camera, with even light on your face.");
      if(mode==="swap" && !refLoaded) notice("Face Swap needs a reference photo (consenting adult) - upload one in the panel.");
    }catch(e){ notice("Lost connection to the local server."); await sleep(1000); }
  }
}
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

// controls
document.querySelectorAll("#backend button").forEach(b => b.onclick = () => {
  backend = b.dataset.b;
  document.querySelectorAll("#backend button").forEach(x => x.classList.toggle("on", x===b));
  $("hqBox").hidden = backend !== "hq";            // enhancer controls only make sense for HQ
  if(backend==="hq") $("hqNote").textContent = "Starting HQ (first load takes ~10 s)...";
});
document.querySelectorAll("#mode button").forEach(b => b.onclick = () => {
  mode = b.dataset.m;
  document.querySelectorAll("#mode button").forEach(x => x.classList.toggle("on", x===b));
  $("forgeBox").hidden = mode!=="forge"; $("swapBox").hidden = mode!=="swap";
});
$("compare").onclick = () => { compare = !compare; $("figOrig").hidden = !compare; $("compare").textContent = compare ? "Hide comparison" : "Compare side by side"; };
$("reset").onclick = () => sliders.forEach(s => $(s).value = defaults[s]);

let refLoaded = false;
$("refFile").onchange = async (e) => {
  const f = e.target.files[0]; if(!f) return;
  $("refState").textContent = "reading…";
  const r = await fetch("/api/reference",{method:"POST",body:f,headers:hdr()});
  const j = await r.json();
  refLoaded = r.ok; $("refState").textContent = r.ok ? "reference loaded" : (j.error||"failed");
};
$("refClear").onclick = async () => { await fetch("/api/reference",{method:"DELETE",headers:hdr()}); refLoaded=false; $("refFile").value=""; $("refState").textContent="removed"; };
// "Next visitor": stop the camera, tell the server to forget the reference photo and
// revoke the token, clear the canvases, and show the consent screen again.
$("endSession").onclick = async () => {
  running = false;
  try{ await fetch("/api/session/end",{method:"POST",headers:hdr()}); }catch(e){}
  if(stream) stream.getTracks().forEach(t => t.stop());
  stream = null; token = null; refLoaded = false;
  $("refFile").value = ""; $("refState").textContent = "";
  [out, orig].forEach(c => c.getContext("2d").clearRect(0,0,c.width,c.height));
  sliders.forEach(s => $(s).value = defaults[s]);
  backend = "fast";                                  // HQ is off by default for every new visitor
  $("enh").checked = false; $("hqBox").hidden = true;
  document.querySelectorAll("#backend button").forEach(x => x.classList.toggle("on", x.dataset.b==="fast"));
  $("hqNote").textContent = "";
  $("agree").checked = false; $("start").disabled = true;
  $("gate").classList.remove("hide"); notice("");
};
window.addEventListener("beforeunload", () => { running = false; });
checkStatus();
