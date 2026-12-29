import base64
import io

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def cam_layer(model, name):
    # same target layers as in the paper (steel/gradcam.py)
    if name == "convnext_tiny":
        return model.stages[-1]
    if name == "efficientnetv2_s":
        return model.conv_head
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]


def grad_cam(model, name, x, target_idx):
    """Grad-CAM for class target_idx as an array in [0, 1], at feature-map size."""
    activations, gradients = {}, {}

    def hook(_module, _inputs, out):
        activations["v"] = out
        out.register_hook(lambda grad: gradients.__setitem__("v", grad))

    handle = cam_layer(model, name).register_forward_hook(hook)
    try:
        logits = model(x)
        model.zero_grad(set_to_none=True)
        logits[0, target_idx].backward()
    finally:
        handle.remove()

    weights = gradients["v"][0].mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * activations["v"][0]).sum(0))
    cam = cam.detach().cpu().numpy()
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam


def jet(v):
    """Jet-like colour map for a [0, 1] array, returns uint8 RGB."""
    v = np.clip(v, 0, 1)
    r = np.clip(np.minimum(4 * v - 1.5, -4 * v + 4.5), 0, 1)
    g = np.clip(np.minimum(4 * v - 0.5, -4 * v + 3.5), 0, 1)
    b = np.clip(np.minimum(4 * v + 0.5, -4 * v + 2.5), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype("uint8")


def overlay(cam, image, size):
    """Blend the heatmap over the image and return it as a PNG data URL."""
    cam_img = Image.fromarray((cam * 255).astype("uint8")).resize((size, size), Image.BILINEAR)
    cam = np.asarray(cam_img, dtype="float32") / 255.0

    base = np.asarray(image.convert("RGB").resize((size, size)), dtype="float32")
    alpha = (0.45 * cam)[..., None]   # cold areas stay close to the original image
    blended = np.clip(base * (1 - alpha) + jet(cam).astype("float32") * alpha, 0, 255).astype("uint8")

    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
