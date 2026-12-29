"""Classify one image and save its Grad-CAM heatmap.

    python demo.py --image samples/scratches_100.jpg
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from steel.config import CLASS_NAMES, IMG_SIZE, ROOT, get_device
from steel.gradcam import GradCAM, cam_for_image, get_target_layer, prepare_for_cam
from steel.models import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="custom_cnn", choices=["custom_cnn", "efficientnetv2_s", "convnext_tiny"])
    ap.add_argument("--weights", default=None, help="default pretrained/custom_cnn_seed42.pt")
    ap.add_argument("--out", default="demo_output.png")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.weights is None:
        if args.model != "custom_cnn":
            ap.error("--weights is needed for this model, see README for the download links")
        args.weights = ROOT / "pretrained" / "custom_cnn_seed42.pt"

    device = get_device(args.device)
    if not Path(args.weights).exists():
        raise SystemExit(f"weights not found: {args.weights} (see the README for the download links)")
    model = prepare_for_cam(load_checkpoint(args.model, args.weights, device))
    cam_engine = GradCAM(model, get_target_layer(model, args.model))

    img = Image.open(args.image).convert("RGB")
    cam, pred, logits = cam_for_image(cam_engine, img, device)
    probs = torch.softmax(logits, dim=0).numpy()

    print(f"prediction: {CLASS_NAMES[pred]} ({probs[pred]:.1%})")
    for i in np.argsort(-probs):
        print(f"  {CLASS_NAMES[i]:<16} {probs[i]:.4f}")

    rgb = np.asarray(img.resize((IMG_SIZE, IMG_SIZE)))
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    axes[0].imshow(rgb)
    axes[0].set_title(Path(args.image).name, fontsize=9)
    axes[1].imshow(rgb)
    axes[1].imshow(cam, cmap="jet", alpha=0.45)
    axes[1].set_title(f"{CLASS_NAMES[pred]} ({probs[pred]:.1%})", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
