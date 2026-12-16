"""Export the fine-tuned ResNet-50 to ONNX for in-browser inference.

Outputs docs/model.onnx (~45 MB) with two outputs:
  probs: [1, 30]       softmax class probabilities
  cams:  [1, 30, 7, 7] raw class activation maps, w_c . A (layer4 features)

Because ResNet-50 ends in global-average-pool -> linear, Grad-CAM on layer4 for
class c equals ReLU(w_c . A) up to a constant, so the browser can reproduce the
Grad-CAM heatmap exactly from `cams` without gradients.

Weights are stored as float16 and cast to float32 at load, halving the file
size while keeping results within ~0.002 of PyTorch. (int8 quantization was
tried and changed predictions noticeably.)

Run from the project root:  .venv/Scripts/python tools/export_onnx.py
"""
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torchvision
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs"
OUT.mkdir(exist_ok=True)

dishes = json.loads((ROOT / "dishes.json").read_text(encoding="utf-8"))
classes = sorted(dishes)

net = torchvision.models.resnet50()
net.fc = nn.Linear(net.fc.in_features, len(classes))
net.load_state_dict(torch.load(ROOT / "resnet50_finetune.pt", map_location="cpu", weights_only=True))
net.eval()


class WithCAM(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        m = self.m
        a = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))))  # [1,2048,7,7]
        logits = m.fc(a.mean((2, 3)))
        cams = torch.einsum("ck,bkhw->bchw", m.fc.weight, a)
        return logits.softmax(1), cams


fp32 = OUT / "model_fp32.onnx"
torch.onnx.export(
    WithCAM(net), torch.randn(1, 3, 224, 224), str(fp32),
    input_names=["input"], output_names=["probs", "cams"], opset_version=17, dynamo=False,
)

# store big weights as float16, cast back to float32 inside the graph
m = onnx.load(str(fp32))
casts = []
for init in m.graph.initializer:
    if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 1024:
        name = init.name
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), name + "__f16"))
        casts.append(helper.make_node("Cast", [name + "__f16"], [name], to=TensorProto.FLOAT))
for node in reversed(casts):
    m.graph.node.insert(0, node)
onnx.checker.check_model(m)
onnx.save(m, str(OUT / "model.onnx"))
fp32.unlink()

# class order + dish info for the browser
(OUT / "dishes.json").write_text(
    json.dumps([{"key": k, **dishes[k]} for k in classes], ensure_ascii=False, indent=1), encoding="utf-8"
)
print("wrote", OUT / "model.onnx", round((OUT / "model.onnx").stat().st_size / 2**20, 1), "MB")
