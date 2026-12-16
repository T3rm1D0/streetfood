"use strict";
// Vietnamese Street-Food Recognizer: runs the model in the browser (onnxruntime-web).

const $ = (id) => document.getElementById(id);
const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const MODEL_URL = "model.onnx";
const MODEL_MB = 45;

const els = {
  inputPanel: $("input-panel"), drop: $("drop"), file: $("file"), fileCapture: $("file-capture"),
  camera: $("camera"), video: $("video"),
  modelStatus: $("model-status"), modelText: $("model-text"), modelPct: $("model-pct"), modelBar: $("model-bar"),
  error: $("error"), loading: $("loading"), results: $("results"),
  imgCrop: $("img-crop"), imgHeat: $("img-heat"), unsure: $("unsure"),
  name: $("dish-name"), desc: $("dish-desc"), ingredients: $("dish-ingredients"),
  meat: $("dish-meat"), veg: $("dish-veg"), allergens: $("dish-allergens"), preds: $("preds"),
};

let stream = null;

// ---------- helpers ----------
function show(el, on) { el.hidden = !on; }

function showError(msg) {
  els.error.textContent = msg;
  show(els.error, !!msg);
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

function canvas(w, h) {
  return Object.assign(document.createElement("canvas"), { width: w, height: h });
}

const nextFrame = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));

// ---------- load dishes + model ----------
const dishesReady = fetch("dishes.json").then((r) => r.json());

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Couldn't download the model (${res.status}).`);
  const total = Number(res.headers.get("content-length")) || MODEL_MB * 1024 * 1024;
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(Math.min(got / total, 1));
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

const sessionReady = (async () => {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const bytes = await fetchWithProgress(MODEL_URL, (f) => {
    const pct = Math.round(f * 100);
    els.modelText.textContent = `Downloading the model (${MODEL_MB} MB, one time only)…`;
    els.modelPct.textContent = pct + "%";
    els.modelBar.style.width = pct + "%";
  });
  els.modelText.textContent = "Starting the model…";
  els.modelPct.textContent = "";
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  show(els.modelStatus, false);
  return session;
})();

sessionReady.catch((err) => {
  els.modelText.textContent = "The model failed to load. Check your connection and reload the page.";
  els.modelPct.textContent = "";
  console.error(err);
});

// ---------- preprocessing (matches Resize(256) + CenterCrop(224)) ----------
async function loadBitmap(blob) {
  try {
    return await createImageBitmap(blob, { imageOrientation: "from-image" });
  } catch {
    const url = URL.createObjectURL(blob);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      return img;
    } finally { URL.revokeObjectURL(url); }
  }
}

function cropToCanvas(src) {
  const w = src.width, h = src.height;
  const side = Math.min(w, h) * SIZE / 256; // the 224 crop out of a 256 short side
  const c = canvas(SIZE, SIZE);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, (w - side) / 2, (h - side) / 2, side, side, 0, 0, SIZE, SIZE);
  return c;
}

function toTensor(c) {
  const { data } = c.getContext("2d").getImageData(0, 0, SIZE, SIZE);
  const n = SIZE * SIZE;
  const f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let ch = 0; ch < 3; ch++) {
      f[ch * n + i] = (data[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
    }
  }
  return new ort.Tensor("float32", f, [1, 3, SIZE, SIZE]);
}

// ---------- Grad-CAM overlay ----------
// The model outputs w_c . A for each class; Grad-CAM = ReLU of that, scaled to 0..1,
// upsampled, coloured with a jet colormap and blended 50/50 with the photo.
function jet(v) {
  const c = (x) => Math.max(0, Math.min(1, x));
  return [c(1.5 - Math.abs(4 * v - 3)), c(1.5 - Math.abs(4 * v - 2)), c(1.5 - Math.abs(4 * v - 1))];
}

function heatmapCanvas(photo, cams, cls, hw) {
  const n = hw * hw;
  const raw = cams.subarray(cls * n, (cls + 1) * n).map((v) => Math.max(0, v));
  let min = Infinity, max = -Infinity;
  for (const v of raw) { min = Math.min(min, v); max = Math.max(max, v); }

  const small = canvas(hw, hw);
  const sctx = small.getContext("2d");
  const sd = sctx.createImageData(hw, hw);
  for (let i = 0; i < n; i++) {
    const g = Math.round(255 * (raw[i] - min) / (max - min + 1e-7));
    sd.data.set([g, g, g, 255], i * 4);
  }
  sctx.putImageData(sd, 0, 0);

  const big = canvas(SIZE, SIZE);
  const bctx = big.getContext("2d", { willReadFrequently: true });
  bctx.imageSmoothingEnabled = true;
  bctx.drawImage(small, 0, 0, SIZE, SIZE); // bilinear upsample
  const mask = bctx.getImageData(0, 0, SIZE, SIZE).data;
  const img = photo.getContext("2d").getImageData(0, 0, SIZE, SIZE).data;

  const out = new Float32Array(SIZE * SIZE * 3);
  let peak = 0;
  for (let i = 0; i < SIZE * SIZE; i++) {
    const col = jet(mask[i * 4] / 255);
    for (let ch = 0; ch < 3; ch++) {
      const v = 0.5 * col[ch] + 0.5 * img[i * 4 + ch] / 255;
      out[i * 3 + ch] = v;
      if (v > peak) peak = v;
    }
  }
  const od = bctx.createImageData(SIZE, SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    od.data.set([out[i * 3] / peak * 255, out[i * 3 + 1] / peak * 255, out[i * 3 + 2] / peak * 255, 255], i * 4);
  }
  bctx.putImageData(od, 0, 0);
  return big;
}

// ---------- prediction ----------
async function analyse(blob) {
  if (!blob) return;
  if (blob.type && !blob.type.startsWith("image/")) {
    showError("Please choose an image file.");
    return;
  }
  showError("");
  show(els.results, false);
  show(els.inputPanel, false);
  show(els.loading, true);

  try {
    let bmp;
    try { bmp = await loadBitmap(blob); } catch { throw new Error("That file isn't an image I can read."); }
    const photo = cropToCanvas(bmp);
    bmp.close?.();

    const [session, dishes] = await Promise.all([sessionReady, dishesReady]);
    await nextFrame(); // let the spinner paint before the heavy work
    const out = await session.run({ input: toTensor(photo) });
    const probs = out.probs.data, cams = out.cams.data, hw = out.cams.dims[2];

    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 3);
    render({
      predictions: order.map((i) => ({ name: dishes[i].name, confidence: probs[i] })),
      dish: dishes[order[0]],
      unsure: probs[order[0]] < 0.5,
      crop: photo.toDataURL("image/jpeg", 0.9),
      heatmap: heatmapCanvas(photo, cams, order[0], hw).toDataURL("image/jpeg", 0.9),
    });
  } catch (err) {
    console.error(err);
    showError(err.message || "Something went wrong. Please try again.");
    show(els.inputPanel, true);
  } finally {
    show(els.loading, false);
  }
}

function render(data) {
  const d = data.dish;
  els.imgCrop.src = data.crop;
  els.imgHeat.src = data.heatmap;
  setView("crop");

  show(els.unsure, data.unsure);
  els.name.textContent = d.name;
  els.desc.textContent = d.desc;
  els.ingredients.textContent = d.ingredients;
  els.meat.textContent = d.meat;

  const veg = String(d.vegetarian).toLowerCase();
  els.veg.replaceChildren(el("span", { class: "tag " + (veg.startsWith("yes") ? "yes" : "no") }, d.vegetarian));

  const allergens = String(d.allergens).split(",").map((s) => s.trim()).filter(Boolean);
  els.allergens.replaceChildren(
    ...allergens.map((a) => el("span", { class: "chip" + (/^none/i.test(a) ? " none" : "") }, a))
  );

  els.preds.replaceChildren(...data.predictions.map((p) => {
    const pct = (p.confidence * 100).toFixed(1);
    return el("li", {},
      el("div", { class: "pred-row" }, el("span", {}, p.name), el("span", {}, pct + "%")),
      el("div", { class: "bar", role: "img", "aria-label": `${p.name}: ${pct} percent` },
        el("i", { style: `width:${Math.max(p.confidence * 100, 1)}%` }))
    );
  }));

  show(els.results, true);
  els.results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function setView(view) {
  show(els.imgCrop, view === "crop");
  show(els.imgHeat, view === "heat");
  document.querySelectorAll(".seg button").forEach((b) => {
    const on = b.dataset.view === view;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", on);
  });
}

function reset() {
  show(els.results, false);
  showError("");
  show(els.inputPanel, true);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ---------- camera ----------
async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    els.fileCapture.click(); // fallback: native camera picker on phones
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 1280 } },
      audio: false,
    });
    els.video.srcObject = stream;
    show(els.drop, false);
    show(els.camera, true);
  } catch {
    els.fileCapture.click();
  }
}

function closeCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  els.video.srcObject = null;
  show(els.camera, false);
  show(els.drop, true);
}

function snap() {
  const v = els.video;
  if (!v.videoWidth) return;
  const c = canvas(v.videoWidth, v.videoHeight);
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob((blob) => { closeCamera(); analyse(blob); }, "image/jpeg", 0.92);
}

// ---------- wiring ----------
$("btn-upload").onclick = () => els.file.click();
$("btn-camera").onclick = openCamera;
$("btn-snap").onclick = snap;
$("btn-cam-close").onclick = closeCamera;
$("btn-again").onclick = reset;

for (const input of [els.file, els.fileCapture]) {
  input.onchange = () => { analyse(input.files[0]); input.value = ""; };
}

els.drop.onclick = () => els.file.click();
els.drop.onkeydown = (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.file.click(); }
};
for (const ev of ["dragenter", "dragover"]) {
  els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.add("over"); });
}
for (const ev of ["dragleave", "drop"]) {
  els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.remove("over"); });
}
els.drop.addEventListener("drop", (e) => analyse(e.dataTransfer.files[0]));

document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) analyse(item.getAsFile());
});

document.querySelectorAll(".seg button").forEach((b) => { b.onclick = () => setView(b.dataset.view); });

// ---------- dish catalog ----------
dishesReady.then((list) => {
  $("catalog-list").replaceChildren(...list.map((d) =>
    el("li", {}, el("strong", {}, d.name), el("span", {}, d.desc))
  ));
}).catch(() => {});

// ---------- offline / install ----------
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
