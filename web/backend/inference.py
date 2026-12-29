import io
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gradcam import grad_cam, overlay
from labels import CLASSES
from models import load_model

IMG_SIZE = 224
# ImageNet mean/std, the grey images are loaded as RGB
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def preprocess(image):
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(image, dtype="float32") / 255.0).permute(2, 0, 1)
    return ((x - MEAN) / STD).unsqueeze(0)


def predict(image_bytes, model_name):
    image = Image.open(io.BytesIO(image_bytes))
    x = preprocess(image)
    model = load_model(model_name)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
    elapsed = (time.perf_counter() - t0) * 1000

    probs = F.softmax(logits, dim=1)[0]
    top_idx = int(probs.argmax())
    ranked = sorted(zip(CLASSES, probs.tolist()), key=lambda p: p[1], reverse=True)

    result = {
        "model": model_name,
        "prediction": ranked[0][0],
        "confidence": ranked[0][1],
        "probabilities": [{"class": c, "prob": p} for c, p in ranked],
        "latency_ms": round(elapsed, 2),
    }
    cam = grad_cam(model, model_name, x, top_idx)
    result["gradcam"] = overlay(cam, image, IMG_SIZE)
    return result
