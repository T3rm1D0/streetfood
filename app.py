import json

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ---------- load dish info and model ----------
dishes = json.load(open("dishes.json", encoding="utf-8"))
classes = sorted(dishes)  # same alphabetical order as torchvision ImageFolder used in training

model = torchvision.models.resnet50()
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("resnet50_finetune.pt", map_location="cpu", weights_only=True))
model.eval()

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
to_input = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

cam = GradCAM(model=model, target_layers=[model.layer4[-1]])


# ---------- prediction ----------
def predict_dish(img):
    if img is None:
        return None, None, ""
    img = crop(img.convert("RGB"))
    x = to_input(img).unsqueeze(0)

    with torch.no_grad():
        p = model(x).softmax(1)[0]
    top = p.topk(3)
    label = {dishes[classes[i]]["name"]: float(v) for v, i in zip(top.values, top.indices)}
    d = dishes[classes[top.indices[0]]]

    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(top.indices[0]))])[0]
    overlay = show_cam_on_image(np.asarray(img, dtype=np.float32) / 255, heat, use_rgb=True)

    note = ""
    if top.values[0] < 0.5:
        note = "⚠️ **Not sure.** It could be any of the top 3 above.\n\n"
    md = (note +
          f"## {d['name']}\n{d['desc']}\n\n"
          f"**Main ingredients:** {d['ingredients']}  \n"
          f"**Meat / seafood:** {d['meat']}  \n"
          f"**Vegetarian:** {d['vegetarian']}  \n"
          f"**Common allergens:** {d['allergens']}\n\n"
          f"*Typical recipe. Recipes vary, so always ask the vendor, especially about allergies.*")
    return label, overlay, md


# ---------- interface ----------
demo = gr.Interface(
    fn=predict_dish,
    inputs=gr.Image(type="pil", sources=["upload", "webcam"], label="Photo of a dish"),
    outputs=[
        gr.Label(num_top_classes=3, label="Prediction"),
        gr.Image(label="What the model looked at (Grad-CAM)"),
        gr.Markdown(),
    ],
    title="Vietnamese Street-Food Recognizer",
    description="Upload or take a photo of a Vietnamese dish. The model (ResNet-50, 84.5% test accuracy) "
                "names it and shows what is usually in it.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(pwa=True)
