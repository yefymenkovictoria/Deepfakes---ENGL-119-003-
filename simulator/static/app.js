// Author: Victoria Yefymenko - ENGL 119 Section 003
// Browser side: grab webcam frames, send each to the local server, draw the fake.
// One frame in flight at a time, so the loop never builds a backlog.
const $ = (id) => document.getElementById(id);
const SEND_W = 480, JPEG_Q = 0.8;
const sliders = ["smile","brow","eyes","jaw","nose","lips","smooth","strength"];
const defaults = Object.fromEntries(sliders.map(s => [s, $(s).value]));
let token = null, mode = "forge", compare = false, running = false;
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
    token = (await (await fetch("/api/consent",{method:"POST"})).json()).token;
    const stream = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720},facingMode:"user"},audio:false});
    video.srcObject = stream; await video.play();
    $("gate").classList.add("hide");
    if(await checkStatus()){ running = true; loop(); }
  }catch(e){ notice("Camera unavailable: " + e.message); }
};

function params(){
  const q = new URLSearchParams({mode});
  sliders.forEach(s => q.set(s, $(s).value));
  return q.toString();
}

let fps = 0, last = performance.now();
async function loop(){
  while(running){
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
      const bmp = await createImageBitmap(await r.blob());
      out.getContext("2d").drawImage(bmp,0,0);
      const now = performance.now(); fps = fps*0.9 + (1000/(now-last))*0.1; last = now;
      $("stats").textContent = `${fps.toFixed(0)} fps · ${ms} ms`;
      notice(face ? "" : "No face found - look at the camera, with even light on your face.");
      if(mode==="swap" && !refLoaded) notice("Face Swap needs a reference photo (consenting adult) - upload one in the panel.");
    }catch(e){ notice("Lost connection to the local server."); await sleep(1000); }
  }
}
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

// controls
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
window.addEventListener("beforeunload", () => { running = false; });
checkStatus();
