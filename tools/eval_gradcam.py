"""Grad-CAM for the trained models on 60 test images (10 per class), scored
against the labelled defect boxes. Also checks how stable the ConvNeXt-Tiny
heatmaps are when the image is slightly perturbed.

    python -m tools.eval_gradcam --weights-dir pretrained
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image, ImageEnhance, ImageFilter

from steel.config import CLASS_NAMES, IDX_TO_CLASS, IMG_SIZE, MODEL_NAMES, ROOT, get_device, seed_everything
from steel.corruptions import add_noise, jpeg_compress
from steel.data import load_split
from steel.gradcam import (GradCAM, box_mask_from_xml, cam_for_image, cam_pearson, get_target_layer,
                           inside_box_ratio, pointing_hit, prepare_for_cam, top_pct_iou)
from steel.models import find_weights, load_checkpoint

PERTURBATIONS = ["gaussian_noise", "blur", "low_contrast", "brightness_down", "jpeg"]


def select_images(frame, per_class=10):
    test = frame[(frame["split"] == "test") & frame["xml_path"].notna()]
    parts = [test[test["class_name"] == c].sort_values("image_id").head(per_class) for c in CLASS_NAMES]
    return pd.concat(parts).reset_index(drop=True)


def perturb_mild(img, kind):
    # weaker than the robustness corruptions, the label should not change
    if kind == "gaussian_noise":
        return add_noise(img, 12.0)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.0))
    if kind == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(0.7)
    if kind == "brightness_down":
        return ImageEnhance.Brightness(img).enhance(0.7)
    if kind == "jpeg":
        return jpeg_compress(img, 45)
    raise ValueError(kind)


def localization(model_name, model, sel, device):
    cam_engine = GradCAM(model, get_target_layer(model, model_name))
    rows, examples = [], {}
    for row in sel.itertuples():
        img = Image.open(row.image_path).convert("RGB")
        cam, pred_idx, _ = cam_for_image(cam_engine, img, device)
        mask, boxes = box_mask_from_xml(row.xml_path)
        pred = IDX_TO_CLASS[pred_idx]
        rows.append({
            "model": model_name, "image_id": row.image_id, "true_class": row.class_name,
            "pred_class": pred, "correct": int(pred == row.class_name),
            "inside_box_ratio": inside_box_ratio(cam, mask),
            "pointing_hit": int(pointing_hit(cam, mask)),
        })
        # keep the first image of each class for the overlay figure
        if row.class_name not in examples:
            rgb = np.asarray(img.resize((IMG_SIZE, IMG_SIZE))) / 255.0
            examples[row.class_name] = (rgb, cam, boxes, pred)
    cam_engine.remove()
    return rows, examples


def draw_overlays(model_name, examples, path):
    classes = [c for c in CLASS_NAMES if c in examples]
    fig, axes = plt.subplots(1, len(classes), figsize=(2.6 * len(classes), 3.0))
    for ax, cls in zip(np.atleast_1d(axes), classes):
        rgb, cam, boxes, pred = examples[cls]
        ax.imshow(rgb)
        ax.imshow(cam, cmap="jet", alpha=0.45)
        for (x0, y0, x1, y1) in boxes:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=1.5))
        ax.set_title(f"{cls}\n-> {pred}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def stability(model, sel, device, model_name="convnext_tiny", per_class=5):
    sub = pd.concat([sel[sel["class_name"] == c].head(per_class) for c in CLASS_NAMES])
    cam_engine = GradCAM(model, get_target_layer(model, model_name))
    rows = []
    for row in sub.itertuples():
        base = Image.open(row.image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        clean_cam, clean_pred, _ = cam_for_image(cam_engine, base, device)
        for kind in PERTURBATIONS:
            cam, pred, _ = cam_for_image(cam_engine, perturb_mild(base, kind), device)
            rows.append({
                "image_id": row.image_id, "true_class": row.class_name, "perturbation": kind,
                "prediction_consistent": int(pred == clean_pred),
                "cam_pearson": cam_pearson(clean_cam, cam),
                "top20_iou": top_pct_iou(clean_cam, cam, pct=0.8),
            })
    cam_engine.remove()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=ROOT / "pretrained")
    ap.add_argument("--out", default=ROOT / "runs" / "posthoc" / "explainability")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    frame = load_split(args.seed, args.data_root) if args.data_root else load_split(args.seed)
    sel = select_images(frame)
    print(f"{len(sel)} test images selected")

    all_rows = []
    for model_name in args.models:
        weights = find_weights(model_name, args.seed, args.weights_dir)
        if weights is None:
            print(f"no weights for {model_name} seed {args.seed}, skipping")
            continue
        model = prepare_for_cam(load_checkpoint(model_name, weights, device))
        rows, examples = localization(model_name, model, sel, device)
        all_rows += rows
        draw_overlays(model_name, examples, out / "overlays" / f"gradcam_overlays_{model_name}.png")

        if model_name == "convnext_tiny":
            stab = stability(model, sel, device)
            stab_dir = out / "stability" / model_name
            stab_dir.mkdir(parents=True, exist_ok=True)
            stab.to_csv(stab_dir / "gradcam_stability.csv", index=False)
            summary = (stab.groupby("perturbation")
                       .agg(prediction_consistency=("prediction_consistent", "mean"),
                            cam_pearson_mean=("cam_pearson", "mean"),
                            top20_iou_mean=("top20_iou", "mean"))
                       .reindex(PERTURBATIONS).round(4))
            summary.to_csv(stab_dir / "gradcam_stability_summary.csv")
            print(summary.to_string())

    if not all_rows:
        raise SystemExit(f"no checkpoints found in {args.weights_dir} for seed {args.seed}")

    per_image = pd.DataFrame(all_rows)
    per_image.to_csv(out / "gradcam_per_image.csv", index=False)
    comparison = (per_image.groupby("model")
                  .agg(n_images=("image_id", "count"),
                       inside_box_ratio_mean=("inside_box_ratio", "mean"),
                       inside_box_ratio_std=("inside_box_ratio", "std"),
                       pointing_hit_rate=("pointing_hit", "mean"))
                  .reindex([m for m in args.models if m in per_image["model"].unique()]).round(4))
    comparison.to_csv(out / "gradcam_model_comparison.csv")
    print(comparison.to_string())
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
