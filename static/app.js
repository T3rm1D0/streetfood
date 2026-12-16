"use strict";

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 1024; // downscale before upload; the model only needs 224px

const els = {
  inputPanel: $("input-panel"), drop: $("drop"), file: $("file"), fileCapture: $("file-capture"),
  camera: $("camera"), video: $("video"),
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

async function downscale(blob) {
  const bmp = await createImageBitmap(blob); // honours EXIF orientation in modern browsers
  const scale = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.round(bmp.width * scale), h = Math.round(bmp.height * scale);
  const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
  canvas.getContext("2d").drawImage(bmp, 0, 0, w, h);
  bmp.close?.();
  return new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.9));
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
    let body = blob;
    try { body = await downscale(blob); } catch { /* unsupported format in browser: send original */ }

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Server error (${res.status})`);
    render(data);
  } catch (err) {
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
  const canvas = Object.assign(document.createElement("canvas"), { width: v.videoWidth, height: v.videoHeight });
  canvas.getContext("2d").drawImage(v, 0, 0);
  canvas.toBlob((blob) => { closeCamera(); analyse(blob); }, "image/jpeg", 0.92);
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
fetch("/api/dishes")
  .then((r) => r.json())
  .then((list) => {
    $("catalog-list").replaceChildren(...list.map((d) =>
      el("li", {}, el("strong", {}, d.name), el("span", {}, d.desc))
    ));
  })
  .catch(() => {});

// ---------- PWA ----------
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}
