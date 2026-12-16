# Vietnamese Street-Food Recognizer

Take a photo of a Vietnamese dish: the app names it (30 classes), shows what is usually in it
(ingredients, meat, vegetarian, allergens) and highlights the part of the photo the model used (Grad-CAM).

- **Model:** ResNet-50 fine-tuned on 30 Vietnamese dishes, 84.5% test accuracy
- **Explainability:** Grad-CAM on the last convolutional block (`layer4`)
- **Live demo (runs in the browser):** https://t3rm1d0.github.io/streetfood/

## Training and results

Training is in [`notebooks/training.ipynb`](notebooks/training.ipynb) (Google Colab, T4 GPU).
To re-run it: open it in Colab, select a GPU runtime, and add your Kaggle API token as a Colab
secret named `KAGGLE_API_TOKEN`. Checkpoints and plots are saved to
`MyDrive/dl-food-project` in your Google Drive.

- **Dataset:** [Vietnamese Foods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) (Kaggle,
  `quandang/vietnamese-foods`), 30 classes, with Train 17,581, Validate 2,515 and Test 5,040 images.
  The classes are imbalanced: Banh pia has 310 training images and Bun bo Hue has 1,071 (3.5x).
- **Preprocessing:** shorter side resized to 256. Training augmentation: RandomResizedCrop(224,
  scale 0.6 to 1), horizontal flip, ColorJitter(0.2). Evaluation: Resize(256) and CenterCrop(224).
- **Training:** mixed precision, AdamW. Transfer learning runs in two stages: (A) frozen backbone,
  new head only, 3 epochs at lr 1e-3; (B) all layers unfrozen, 7 epochs at lr 1e-4 with a cosine
  schedule. The checkpoint with the best validation accuracy is kept.

**Experiments**, ranked by best validation accuracy:

| Experiment | What changes | Val acc |
|---|---|---|
| **ResNet-50 fine-tuned (final)** | ImageNet weights, augmentation, AdamW | **0.853** |
| ResNet-50 + weighted loss | class-weighted cross-entropy for imbalance | 0.852 |
| ResNet-50, no augmentation | overfits: train acc 0.999 | 0.837 |
| ResNet-18 | smaller backbone | 0.819 |
| ResNet-50 + SGD | SGD with momentum instead of AdamW | 0.793 |
| Small CNN from scratch | 4 conv blocks, 1.2M params, 15 epochs | 0.671 |

**Final model on the test set:** 84.46% top-1 and 94.70% top-3 accuracy. The weighted loss gave
the same balanced accuracy (0.853) and only slightly better recall on the 5 rarest dishes (0.875
vs 0.870), so the simpler baseline was kept. The most common confusions are between visually
similar dishes: Banh chung predicted as Banh tet (10.8%), Bun rieu as Bun bo Hue (8.7%), and Banh
canh as Hu tieu (7.8%).

Figures from the notebook are in [`figures/`](figures/): class counts, augmentation, training
curves, confusion matrix, mistakes, and Grad-CAM examples.

## Run with Docker

Requires Docker (Docker Desktop on Windows/macOS).

```bash
docker compose up --build
```

| Demo | URL | Code |
|---|---|---|
| Gradio demo | http://localhost:7860 | `app.py` |
| Custom web app (FastAPI + HTML/JS) | http://localhost:8000 | `server.py`, `static/` |

The first build downloads PyTorch (CPU) and takes a few minutes; the image is about 3 GB.
If a port is already in use: `WEB_PORT=8001 GRADIO_PORT=7861 docker compose up --build`
(PowerShell: `$env:WEB_PORT=8001; docker compose up --build`).

Without Compose:

```bash
docker build -t streetfood .
docker run -p 7860:7860 streetfood                                                      # Gradio
docker run -p 8000:8000 streetfood uvicorn server:app --host 0.0.0.0 --port 8000        # web app
```

## Run without Docker

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
python app.py                                     # Gradio on http://localhost:7860
uvicorn server:app --port 8000                    # web app on http://localhost:8000
```

## Project structure

```
notebooks/training.ipynb  Data prep, experiments, evaluation, Grad-CAM (Colab)
figures/               Plots exported from the notebook
app.py                 Gradio demo: prediction, top-3 label, Grad-CAM overlay, dish info
server.py              FastAPI backend: POST /api/predict (image bytes -> JSON), GET /api/dishes
static/                Frontend for server.py (upload, drag-and-drop, camera, PWA)
dishes.json            Dish info for the 30 classes (name, description, ingredients, allergens)
resnet50_finetune.pt   Fine-tuned ResNet-50 weights (state_dict)
Dockerfile             CPU image that runs either demo
docker-compose.yml     Starts both demos
requirements.txt       Pinned Python dependencies
tools/export_onnx.py   Exports the model to ONNX for the in-browser version
docs/                  Static in-browser version (onnxruntime-web), served by GitHub Pages
```

## How prediction works

1. Resize the shorter side to 256, center-crop 224x224, normalize with ImageNet mean/std.
2. ResNet-50 forward pass, softmax, top-3 classes. If the top probability is under 50%, the
   app says it is not sure.
3. Grad-CAM for the top class on `layer4`, overlaid on the cropped photo.
4. Look up the predicted class in `dishes.json`. Class index order is alphabetical, matching
   `torchvision.datasets.ImageFolder` used in training.

**In-browser version (`docs/`):** `tools/export_onnx.py` exports the model to ONNX with
float16 weights (45 MB, probabilities within 0.002 of PyTorch). Because ResNet-50 ends in
global average pooling followed by one linear layer, Grad-CAM for class *c* equals
ReLU(w_c · A) up to a constant, where A is the `layer4` feature map. So the ONNX model outputs
these class activation maps directly, and the browser reproduces the Grad-CAM heatmap with
no gradient computation. No server is needed, and photos never leave the device.

## Disclaimer

Dish information describes a typical recipe. Recipes vary; always ask the vendor, especially
about allergies.
