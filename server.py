"""Web app for the Vietnamese Street-Food Recognizer.

Run:  uvicorn server:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000
"""
import base64
import io
import json
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

ROOT = Path(__file__).parent
MAX_UPLOAD = 15 * 1024 * 1024  # 15 MB

# ---------- load dish info and model ----------
dishes = json.loads((ROOT / "dishes.json").read_text(encoding="utf-8"))
classes = sorted(dishes)  # same alphabetical order as torchvision ImageFolder used in training

model = torchvision.models.resnet50()
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load(ROOT / "resnet50_finetune.pt", map_location="cpu", weights_only=True))
model.eval()

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
to_input = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
cam_lock = threading.Lock()  # Grad-CAM hooks keep per-call state


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def predict(img: Image.Image) -> dict:
    img = crop(ImageOps.exif_transpose(img).convert("RGB"))
    x = to_input(img).unsqueeze(0)

    with cam_lock:
        with torch.no_grad():
            p = model(x).softmax(1)[0]
        top = p.topk(3)
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(top.indices[0]))])[0]
    overlay = show_cam_on_image(np.asarray(img, dtype=np.float32) / 255, heat, use_rgb=True)

    return {
        "predictions": [
            {"key": classes[i], "name": dishes[classes[i]]["name"], "confidence": float(v)}
            for v, i in zip(top.values, top.indices)
        ],
        "dish": dishes[classes[top.indices[0]]],
        "unsure": bool(top.values[0] < 0.5),
        "crop": to_data_url(img),
        "heatmap": to_data_url(Image.fromarray(overlay)),
    }


# ---------- web app ----------
app = FastAPI(title="Vietnamese Street-Food Recognizer")


@app.post("/api/predict")
async def api_predict(request: Request):
    body = await request.body()
    if not body:
        raise HTTPException(400, "No image received.")
    if len(body) > MAX_UPLOAD:
        raise HTTPException(413, "Image is too large (max 15 MB).")
    try:
        img = Image.open(io.BytesIO(body))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file isn't an image I can read.")
    return await run_in_threadpool(predict, img)


@app.get("/api/dishes")
def api_dishes():
    return [{"key": k, **dishes[k]} for k in classes]


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/", StaticFiles(directory=ROOT / "static"), name="static")
