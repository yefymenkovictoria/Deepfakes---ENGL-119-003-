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
  token: null, running: false, refLoaded: false, quality: "high", fps: 0, attackImage: null,
  screenFrame: null, safeguardState: null,
  hdr(){ return {"X-Consent-Token": this.token}; },
  showScreens(source){
    const w = source.videoWidth || source.naturalWidth || source.width;
    const h = source.videoHeight || source.naturalHeight || source.height;
    if(!w || !h) return;
    this.screenFrame = source;
    ["detection", "watermark", "hash", "literacy", "combined"].forEach(id => {
      const screen = $("screen-" + id);
      if(screen.width !== w || screen.height !== h){ screen.width = w; screen.height = h; }
      screen.getContext("2d").drawImage(source, 0, 0, w, h);
    });
    if(this.safeguardState) this.renderSafeguardViews(this.safeguardState);
  },
  renderSafeguardViews(state){
    this.safeguardState = state;
    const source = this.screenFrame;
    if(!source || !state) return;
    const paint = (id, heading, detail, tone, blocked) => {
      const canvas = $("screen-" + id), ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
      ctx.drawImage(source, 0, 0, w, h);
      if(blocked){
        ctx.fillStyle = "rgba(5, 7, 20, .86)"; ctx.fillRect(0, 0, w, h);
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillStyle = "#ff9a86"; ctx.font = "700 " + Math.max(17, w * .075) + "px sans-serif";
        ctx.fillText("BLOCKED", w / 2, h * .48);
        ctx.fillStyle = "#f5f4ff"; ctx.font = "600 " + Math.max(11, w * .035) + "px sans-serif";
        ctx.fillText(detail, w / 2, h * .62, w * .88);
      }
      const barH = Math.max(34, h * .13);
      ctx.fillStyle = tone === "good" ? "rgba(17, 92, 70, .94)" : tone === "warn" ? "rgba(126, 73, 22, .94)" : "rgba(135, 45, 49, .94)";
      ctx.fillRect(0, 0, w, barH);
      ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillStyle = "#fff"; ctx.font = "700 " + Math.max(11, w * .035) + "px sans-serif";
      ctx.fillText(heading, 10, barH * .34, w - 20);
      ctx.fillStyle = "#f2efff"; ctx.font = "500 " + Math.max(10, w * .026) + "px sans-serif";
      ctx.fillText("SIMULATED SAFEGUARD VIEW", 10, barH * .75, w - 20);
      if(!blocked){
        const footH = Math.max(30, h * .11);
        ctx.fillStyle = "rgba(5, 7, 20, .86)"; ctx.fillRect(0, h - footH, w, footH);
        ctx.fillStyle = "#fff"; ctx.font = "600 " + Math.max(10, w * .028) + "px sans-serif";
        ctx.textAlign = "center"; ctx.fillText(detail, w / 2, h - footH / 2, w - 16);
      }
    };
    const {results, caught, enabled} = state;
    paint("detection", "DETECTION", !enabled.detection ? "OFF · frame passes through" : caught.detection ? "FLAGGED · platform gate blocks this frame" : "MISSED · fake remains visible", !enabled.detection ? "warn" : caught.detection ? "block" : "warn", enabled.detection && caught.detection);
    paint("watermark", "WATERMARK", !enabled.watermark ? "OFF · no provenance check" : caught.watermark ? "MARK VERIFIED · AI origin trace found" : "MARK LOST · origin is not verified", !enabled.watermark ? "warn" : caught.watermark ? "good" : "warn", false);
    if(enabled.watermark && caught.watermark){
      const canvas = $("screen-watermark"), ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
      const bits = Math.round(results.watermark.score * 32);
      const boxW = w * .72, boxH = Math.max(58, h * .23), x = (w - boxW) / 2, y = h * .43;
      ctx.fillStyle = "rgba(8, 11, 29, .82)"; ctx.fillRect(x, y, boxW, boxH);
      ctx.strokeStyle = "rgba(178, 151, 255, .95)"; ctx.lineWidth = Math.max(2, w * .006); ctx.strokeRect(x, y, boxW, boxH);
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillStyle = "#d8c9ff";
      ctx.font = "700 " + Math.max(12, w * .038) + "px sans-serif";
      ctx.fillText("DECODED PAYLOAD · ENGL", w / 2, y + boxH * .38, boxW - 12);
      ctx.fillStyle = "#fff"; ctx.font = "500 " + Math.max(10, w * .027) + "px sans-serif";
      ctx.fillText(bits + " / 32 bits recovered · visible preview only", w / 2, y + boxH * .72, boxW - 12);
    }
    paint("hash", "PERCEPTUAL HASH", !enabled.hash ? "OFF · frame passes through" : caught.hash ? "KNOWN MATCH · platform blocks repost" : "NO MATCH · edited fake can be reposted", !enabled.hash ? "warn" : caught.hash ? "block" : "warn", enabled.hash && caught.hash);
    paint("literacy", "HUMAN REVIEW", state.humanFlagged ? "YOU FLAGGED IT · held for review" : "CHECK face edge, texture, light and motion", state.humanFlagged ? "block" : "warn", state.humanFlagged);
    const combinedHeading = state.combinedBlocked ? "COMBINED GATE · BLOCKED" : state.humanReview ? "COMBINED GATE · HELD FOR REVIEW" : "COMBINED GATE · PASSED";
    const combinedDetail = state.combinedBlocked ? "The enabled layers reached the 3-point block threshold" : state.humanFlagged ? "A person flagged it; the stack is holding for another signal" : state.humanReview ? "A person must decide before this frame is shared" : "The enabled layers did not block this fake";
    paint("combined", combinedHeading, combinedDetail, state.combinedBlocked ? "block" : state.humanReview ? "warn" : "good", state.combinedBlocked || state.humanReview);
  },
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
  $("photoBankBtn").disabled = !ok;
  if(!Demo.token) chip("consentChip", ok ? "consent ticked" : "no consent", ok);
  if(ok && !Demo.running) status("Press Start to turn the camera on, then choose a reference photo.");
};

async function usePhotoBlob(blob){
  try{
    await ensureToken();
    status("Reading the reference photo...");
    const r = await fetch("/api/reference", {method: "POST", body: blob, headers: Demo.hdr()});
    const j = await r.json();
    Demo.refLoaded = r.ok;
    status(r.ok ? "Reference loaded with a 28% visible watermark, applied before the face swap." + (Demo.running ? "" : " Press Start.") : (j.error || "Could not use that photo."));
    if(r.ok) $("photoBankDialog").close();
    return r.ok;
  }catch(err){ status("Could not load photo: " + err.message); return false; }
}

let bankFile = null, bankObjectUrls = [];
const bankStatus = (message) => { $("photoBankStatus").textContent = message || ""; };
async function refreshPhotoBank(){
  await ensureToken();
  const r = await fetch("/api/photo-bank", {headers: Demo.hdr()});
  const data = await r.json();
  if(!r.ok) throw new Error(data.error || "Could not open photo bank");
  bankObjectUrls.forEach(URL.revokeObjectURL); bankObjectUrls = [];
  const grid = $("photoBankGrid"); grid.replaceChildren();
  if(!data.photos.length){ grid.innerHTML = '<p class="caption bank-empty">Your photo bank is empty. Add an approved photo above.</p>'; return; }
  for(const [index, photo] of data.photos.entries()){
    const imageResponse = await fetch("/api/photo-bank/" + photo.id, {headers: Demo.hdr()});
    if(!imageResponse.ok) continue;
    const url = URL.createObjectURL(await imageResponse.blob()); bankObjectUrls.push(url);
    const card = document.createElement("article"); card.className = "photo-bank-card";
    const img = document.createElement("img"); img.src = url; img.alt = "Photo bank image " + (index + 1);
    const title = document.createElement("span"); title.textContent = "Reference photo " + (index + 1);
    const use = document.createElement("button"); use.className = "primary"; use.textContent = "Use for deepfake";
    use.onclick = async () => { use.disabled = true; await usePhotoBlob(await (await fetch(url)).blob()); use.disabled = false; };
    const remove = document.createElement("button"); remove.className = "ghost danger-text"; remove.textContent = "Remove";
    remove.onclick = async () => {
      const deleted = await fetch("/api/photo-bank/" + photo.id, {method: "DELETE", headers: Demo.hdr()});
      if(deleted.ok) refreshPhotoBank().catch(e => bankStatus(e.message));
    };
    card.append(img, title, use, remove); grid.append(card);
  }
}

$("photoBankBtn").onclick = () => {
  $("photoBankDialog").showModal(); bankStatus("Loading your local photo bank...");
  refreshPhotoBank().then(() => bankStatus("")).catch(e => bankStatus(e.message));
};
$("closePhotoBank").onclick = () => $("photoBankDialog").close();
$("photoBankDialog").addEventListener("close", () => {
  bankObjectUrls.forEach(URL.revokeObjectURL); bankObjectUrls = [];
  $("photoBankGrid").replaceChildren(); bankFile = null; $("bankFile").value = "";
  $("addBankPhoto").disabled = true; bankStatus("");
});
$("bankFile").onchange = (e) => {
  bankFile = e.target.files[0] || null; $("addBankPhoto").disabled = !bankFile;
  bankStatus(bankFile ? "Ready to add " + bankFile.name : "");
};
$("addBankPhoto").onclick = async () => {
  if(!bankFile) return;
  const add = $("addBankPhoto"); add.disabled = true; bankStatus("Adding photo to this computer’s bank...");
  try{
    await ensureToken();
    const r = await fetch("/api/photo-bank", {method: "POST", body: bankFile, headers: Demo.hdr()});
    const data = await r.json(); if(!r.ok) throw new Error(data.error || "Could not add photo");
    const blob = bankFile; bankFile = null; $("bankFile").value = "";
    await refreshPhotoBank(); bankStatus("Photo added. Loading it as the reference...");
    await usePhotoBlob(blob);
  }catch(err){ bankStatus(err.message); }
  finally{ add.disabled = !bankFile; }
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
  Demo.attackImage = null; Demo.screenFrame = null; Demo.safeguardState = null;
  try{ if(Demo.token) await fetch("/api/session/end", {method: "POST", headers: Demo.hdr()}); }catch(e){}
  if(stream) stream.getTracks().forEach(t => t.stop());
  stream = null; Demo.token = null; Demo.refLoaded = false;
  live.srcObject = null; $("livePh").hidden = false; $("outPh").hidden = false;
  $("livePanel").classList.remove("on"); $("outPanel").classList.remove("on");
  out.getContext("2d").clearRect(0, 0, out.width, out.height);
  $("stats").textContent = "";
  ["detection", "watermark", "hash", "literacy", "combined"].forEach(id => {
    const canvas = $("screen-" + id); canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  });
  $("toggle").textContent = "Start"; $("toggle").className = "primary";
  $("agree").checked = false; $("agree").onchange();
  chip("consentChip", "no consent", false);
  Demo.onStop.forEach(f => f());
  if($("photoBankDialog").open) $("photoBankDialog").close();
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
      Demo.showScreens(Demo.attackImage || bmp);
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
