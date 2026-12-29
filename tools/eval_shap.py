"""SHAP (GradientExplainer) for ConvNeXt-Tiny on the same 60 test images used
for Grad-CAM, scored against the labelled defect boxes.

Needs `pip install shap`. Slow on CPU.

    python -m tools.eval_shap --weights-dir pretrained
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from PIL import Image

from steel.config import CLASS_NAMES, IMG_SIZE, ROOT, get_device, seed_everything
from steel.data import load_split
from steel.gradcam import EVAL_TF, parse_voc_xml, prepare_for_cam
from steel.models import find_weights, load_checkpoint

MODEL = "convnext_tiny"
BG_PER_CLASS = 2    # background images taken from the training split
BATCH_SIZE = 4


def box_mask(xml_path, size=IMG_SIZE):
    boxes, (w, h) = parse_voc_xml(xml_path)
    mask = np.zeros((size, size), dtype=bool)
    for xmin, ymin, xmax, ymax in boxes:
        x1, x2 = np.clip([round(xmin * size / w), round(xmax * size / w)], 0, size - 1).astype(int)
        y1, y2 = np.clip([round(ymin * size / h), round(ymax * size / h)], 0, size - 1).astype(int)
        mask[y1:y2 + 1, x1:x2 + 1] = True
    return mask


def to_hwc(values):
    """SHAP values of one batch as (N, H, W, 3), still signed."""
    arr = np.asarray(values)
    if arr.ndim == 5 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.shape[1] in (1, 3):
        arr = np.transpose(arr, (0, 2, 3, 1))
    return np.nan_to_num(arr)


def inside_box_ratio(attr, mask):
    total = float(attr.sum())
    return float(attr[mask].sum() / total) if total > 0 else 0.0


def pointing_hit(attr, mask):
    if attr.max() <= 0:
        return 0
    y, x = np.unravel_index(np.argmax(attr), attr.shape)
    return int(mask[y, x])


def top_percent_iou(attr, mask, pct=20):
    """IoU between the top pct% pixels of the map and the boxes."""
    if attr.max() <= 0:
        return 0.0
    top = attr >= np.percentile(attr, 100 - pct)
    union = np.logical_or(top, mask).sum()
    return float(np.logical_and(top, mask).sum() / union) if union > 0 else 0.0


def plot_by_class(by_class, path):
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(len(by_class))
    w = 0.25
    ax.bar(x - w, by_class["inside_box_ratio_mean"], w, label="Inside-box ratio", color="#3B7DD8", zorder=3)
    ax.bar(x, by_class["pointing_hit_rate"], w, label="Pointing hit", color="#E07A3F", zorder=3)
    ax.bar(x + w, by_class["top20_iou_mean"], w, label="Top-20% IoU", color="#4FA774", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ") for c in by_class["true_class"]], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean localization score")
    ax.set_title(f"SHAP localization on the seed 42 test subset (n={int(by_class['n_images'].sum())})", pad=28)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    ax.grid(axis="y", color="#DCDCDC", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_examples(examples, path):
    """One row per class: image, signed SHAP map, |SHAP| over the image."""
    classes = [c for c in CLASS_NAMES if c in examples]
    fig, axes = plt.subplots(len(classes), 3, figsize=(8.2, 2.05 * len(classes)), squeeze=False)
    for i, cls in enumerate(classes):
        image, signed, pred, image_id = examples[cls]
        signed = signed.mean(axis=-1)
        vmax = np.percentile(np.abs(signed), 99) + 1e-9
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"{image_id} ({cls})", fontsize=8)
        axes[i, 1].imshow(signed, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        axes[i, 1].set_title("signed SHAP", fontsize=8)
        axes[i, 2].imshow(image)
        axes[i, 2].imshow(np.abs(signed), cmap="magma", alpha=0.48)
        axes[i, 2].set_title(f"pred: {pred}", fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def load_batch(paths, device):
    return torch.stack([EVAL_TF(Image.open(p).convert("RGB")) for p in paths]).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=ROOT / "pretrained")
    ap.add_argument("--out", default=ROOT / "runs" / "posthoc" / "shap")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--shap-seed", type=int, default=42, help="seed for the random sampling inside SHAP")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    frame = load_split(args.seed, args.data_root) if args.data_root else load_split(args.seed)
    rows = (frame[(frame["split"] == "test") & frame["xml_path"].notna()]
            .sort_values("image_id").groupby("class_name", sort=False).head(args.per_class)
            .reset_index(drop=True))
    bg_rows = (frame[frame["split"] == "train"].sort_values("image_id")
               .groupby("class_name", sort=False).head(BG_PER_CLASS))

    weights = find_weights(MODEL, args.seed, args.weights_dir)
    if weights is None:
        raise SystemExit(f"no {MODEL} weights for seed {args.seed} in {args.weights_dir}")
    model = prepare_for_cam(load_checkpoint(MODEL, weights, device))
    explainer = shap.GradientExplainer(model, load_batch(bg_rows["image_path"], device))

    results, examples = [], {}
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows.iloc[start:start + BATCH_SIZE]
        x = load_batch(batch["image_path"], device)
        with torch.no_grad():
            conf, pred = torch.softmax(model(x), dim=1).max(dim=1)
        # explain only the predicted class
        # rseed fixes the random background mixing, so a rerun gives the same maps
        values, _ = explainer.shap_values(x, ranked_outputs=1, rseed=args.shap_seed)
        signed = to_hwc(values)
        attrs = np.abs(signed).mean(axis=-1)

        for j, row in enumerate(batch.itertuples(index=False)):
            mask = box_mask(row.xml_path)
            results.append({
                "image_id": row.image_id,
                "true_class": row.class_name,
                "predicted_class": CLASS_NAMES[int(pred[j])],
                "confidence": float(conf[j]),
                "inside_box_ratio": inside_box_ratio(attrs[j], mask),
                "pointing_hit": pointing_hit(attrs[j], mask),
                "top20_iou": top_percent_iou(attrs[j], mask),
                "box_area_fraction": float(mask.mean()),
            })
            if row.class_name not in examples:
                image = np.asarray(Image.open(row.image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))) / 255.0
                examples[row.class_name] = (image, signed[j], CLASS_NAMES[int(pred[j])], row.image_id)
        print(f"{min(start + BATCH_SIZE, len(rows))}/{len(rows)}")

    loc = pd.DataFrame(results)
    loc.round(6).to_csv(out / "shap_localization_metrics_60.csv", index=False)
    summary = pd.DataFrame([{
        "n_images": len(loc),
        "inside_box_ratio_mean": loc["inside_box_ratio"].mean(),
        "inside_box_ratio_std": loc["inside_box_ratio"].std(ddof=0),
        "pointing_hit_rate": loc["pointing_hit"].mean(),
        "top20_iou_mean": loc["top20_iou"].mean(),
        "top20_iou_std": loc["top20_iou"].std(ddof=0),
        "background_images": len(bg_rows),
    }])
    summary.round(6).to_csv(out / "shap_localization_summary_60.csv", index=False)
    by_class = (loc.groupby("true_class")
                .agg(n_images=("image_id", "count"),
                     inside_box_ratio_mean=("inside_box_ratio", "mean"),
                     pointing_hit_rate=("pointing_hit", "mean"),
                     top20_iou_mean=("top20_iou", "mean"))
                .reindex(CLASS_NAMES).reset_index())
    by_class.round(6).to_csv(out / "shap_localization_by_class_60.csv", index=False)
    plot_by_class(by_class, out / "fig_shap_localization_metrics_60.pdf")
    plot_examples(examples, out / "fig_shap_convnext_tiny_representative_60.pdf")
    print(summary.round(4).to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
