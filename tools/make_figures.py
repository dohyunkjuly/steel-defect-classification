"""Draw the figures of the paper from the saved result files.

    python -m tools.make_figures                   # paper results in results/
    python -m tools.make_figures --results runs    # your own runs

The dataset figures need the images, they are skipped if data/NEU-DET is missing.
The Grad-CAM and SHAP image panels are made by tools.eval_gradcam and tools.eval_shap.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from PIL import Image

from steel.config import (CLASS_NAMES, DATA_ROOT, IMAGENET_MEAN, IMAGENET_STD, MODEL_LABELS, MODEL_NAMES,
                          ROOT, SPLIT_DIR, seed_everything)
from steel.corruptions import CORRUPTIONS
from steel.data import AUG_POLICIES, build_transforms, index_dataset
from steel.gradcam import parse_voc_xml
from steel.plots import MODEL_COLORS, PALETTE, set_style
from tools.make_tables import (AUG_ORDER, STRATEGY_ORDER, confusion_matrices, efficiency_table, load_runs,
                               macro_f1_table, present, recall_table, split_table)


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}.pdf")


# ---- main comparison

def fig_model_macro_f1(runs, out):
    agg = macro_f1_table(runs)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar([MODEL_LABELS[m] for m in agg.index], agg["mean"], yerr=agg["std"], capsize=5,
           color=[MODEL_COLORS[m] for m in agg.index], edgecolor="white", linewidth=0.9, zorder=3)
    ax.set_ylabel("Test macro-F1 (mean ± std over seeds)")
    ax.set_title("Main Model Comparison (RQ1)")
    ax.set_ylim(min(0.0, agg["mean"].min() - 0.1), 1.02)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out, "fig_model_macro_f1")


def fig_classwise_recall(runs, out):
    pivot = recall_table(runs)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(pivot.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Recall")
    ax.set_title("Per-Class Recall by Model (RQ2)")
    fig.tight_layout()
    save(fig, out, "fig_classwise_recall_heatmap")


def fig_confusion_matrices(run_dir, out):
    cms = confusion_matrices(run_dir)
    fig, axes = plt.subplots(1, len(cms), figsize=(4.2 * len(cms), 4), squeeze=False)
    for ax, (m, cm) in zip(axes[0], cms.items()):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(6))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(6))
        ax.set_yticklabels(CLASS_NAMES, fontsize=7)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black", fontsize=6)
        ax.set_title(MODEL_LABELS[m], fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle("Row-Normalized Confusion Matrices (summed over seeds)", fontsize=11)
    fig.tight_layout()
    save(fig, out, "fig_confusion_matrices")


def fig_efficiency(runs, out):
    g = efficiency_table(runs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sizes = g["size_mb"] / g["size_mb"].max() * 900 + 100   # bubble area follows model size
    ax.scatter(g["latency_ms"], g["macro_f1"], s=sizes, alpha=0.75,
               c=[MODEL_COLORS[m] for m in g.index], edgecolor="#333333", linewidth=1.2, zorder=3)
    for m in g.index:
        ax.annotate(f"{MODEL_LABELS[m]}\n({g.loc[m, 'size_mb']:.0f} MB)",
                    (g.loc[m, "latency_ms"], g.loc[m, "macro_f1"]),
                    xytext=(8, 0), textcoords="offset points", fontsize=8, va="center")
    ax.set_xlabel("Batch-1 inference latency (ms)  —  lower is better")
    ax.set_ylabel("Test macro-F1  —  higher is better")
    ax.set_title("Accuracy vs Latency Trade-off (RQ4)\nbubble size ∝ model size")
    fig.tight_layout()
    save(fig, out, "fig_efficiency_pareto")


def fig_training_curves(run_dir, out, seed=42):
    models = [m for m in MODEL_NAMES if (run_dir / f"{m}__moderate__full__seed{seed}" / "history.csv").exists()]
    if not models:
        return
    fig, axes = plt.subplots(2, len(models), figsize=(4.4 * len(models), 6.2), squeeze=False)
    for k, m in enumerate(models):
        h = pd.read_csv(run_dir / f"{m}__moderate__full__seed{seed}" / "history.csv")
        top, bottom = axes[0, k], axes[1, k]
        top.plot(h["epoch"], h["train_loss"], label="train loss")
        top.plot(h["epoch"], h["val_loss"], label="val loss")
        top.set_title(MODEL_LABELS[m], fontsize=11, fontweight="normal")
        top.set_ylabel("Loss")
        top.legend()
        bottom.plot(h["epoch"], h["val_acc"], color=PALETTE[2], lw=2.2, label="val accuracy")
        bottom.plot(h["epoch"], h["val_macro_f1"], color=PALETTE[3], lw=1.2, label="val macro-F1")
        bottom.set_ylim(0, 1.02)
        bottom.set_xlabel("Epoch")
        bottom.set_ylabel("Score")
        bottom.legend(loc="lower right")
    fig.suptitle(f"Training and validation behaviour for the main comparison runs (seed {seed})",
                 fontsize=11)
    fig.tight_layout()
    save(fig, out, f"fig_training_validation_curves_seed{seed}")


# ---- ablations

def fig_augmentation(runs, out):
    a = runs.groupby("augmentation")["macro_f1"].agg(["mean", lambda s: s.std(ddof=0)])
    a.columns = ["mean", "std"]
    a = a.reindex([p for p in AUG_ORDER if p in a.index])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.errorbar(a.index, a["mean"], yerr=a["std"], marker="o", capsize=4, color="#2E75B6")
    ax.set_xlabel("Augmentation policy")
    ax.set_ylabel("Test macro-F1 (mean ± std)")
    ax.set_title("Augmentation Strength vs Performance (RQ6)\nConvNeXt-Tiny, full fine-tuning")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out, "fig_augmentation_ablation")


def fig_finetuning(runs, out):
    models = present(runs)
    x = np.arange(len(STRATEGY_ORDER))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, m in enumerate(models):
        f1 = [runs[(runs["model"] == m) & (runs["strategy"] == s)]["macro_f1"] for s in STRATEGY_ORDER]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, [g.mean() for g in f1], width,
               yerr=[g.std(ddof=0) for g in f1], capsize=4, label=MODEL_LABELS[m],
               color=MODEL_COLORS[m], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(STRATEGY_ORDER)
    ax.set_xlabel("Fine-tuning strategy")
    ax.set_ylabel("Test macro-F1 (mean ± std)")
    ax.set_title("Fine-tuning Strategy Comparison (RQ7)\nmoderate augmentation")
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out, "fig_finetuning_ablation")


# ---- robustness

def fig_robustness_severity(rob, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in present(rob):
        s = rob[rob["model"] == m].groupby("severity")["macro_f1"].mean()
        ax.plot(s.index, s.values, marker="o", lw=2, mfc="white", mew=1.5,
                color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    ax.set_xticks(sorted(rob["severity"].unique()))
    ax.set_xlabel("Severity (0 = clean)")
    ax.set_ylabel("Macro-F1 (avg over corruptions & seeds)")
    ax.set_title("Robustness to Test-Time Degradation (RQ8)")
    ax.legend()
    fig.tight_layout()
    save(fig, out, "fig_robustness_severity")


def fig_robustness_per_corruption(rob, out):
    corruptions = [c for c in CORRUPTIONS if c in rob["corruption"].unique()]
    clean = rob[rob["corruption"] == "clean"].groupby("model")["macro_f1"].mean()
    fig, axes = plt.subplots(1, len(corruptions), figsize=(3.3 * len(corruptions), 3.8), sharey=True, squeeze=False)
    for ax, corruption in zip(axes[0], corruptions):
        for m in present(rob):
            sub = rob[(rob["model"] == m) & (rob["corruption"] == corruption)].groupby("severity")["macro_f1"].mean()
            ax.plot([0] + list(sub.index), [clean[m]] + list(sub.values), marker="o", lw=2, mfc="white",
                    mew=1.4, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        ax.set_title(corruption.replace("_", " "))
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("Severity")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Macro-F1")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Per-Model Robustness by Corruption Task (RQ8)", y=1.04, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig_robustness_per_corruption")


# ---- explainability

def fig_gradcam_comparison(gc, out):
    g = gc.groupby("model").agg(ratio=("inside_box_ratio", "mean"),
                                ratio_std=("inside_box_ratio", lambda s: s.std(ddof=0)),
                                hit=("pointing_hit", "mean")).reindex(present(gc))
    x = np.arange(len(g))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, g["ratio"], width, yerr=g["ratio_std"], capsize=4, label="inside-box ratio",
           color=PALETTE[0], edgecolor="white", linewidth=0.8, zorder=3)
    ax.bar(x + width / 2, g["hit"], width, label="pointing hit rate",
           color=PALETTE[2], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in g.index])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Grad-CAM Localization by Model (RQ3)")
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out, "fig_gradcam_comparison")


def fig_gradcam_stability(stab, out):
    s = stab.set_index("perturbation")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    s[["prediction_consistency", "cam_pearson_mean", "top20_iou_mean"]].plot(
        kind="bar", ax=ax, color=PALETTE[:3], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_title("ConvNeXt-Tiny Grad-CAM Stability (RQ3)")
    ax.set_ylabel("Score (higher = more stable)")
    ax.set_ylim(0, 1.05)
    ax.legend(["prediction consistency", "CAM Pearson", "top-20% IoU"], fontsize=8)
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    save(fig, out, "fig_gradcam_stability")


# ---- dataset

def fig_class_distribution(out, seed=42):
    t = split_table(pd.read_csv(SPLIT_DIR / f"split_seed_{seed}.csv")).set_index("Class")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bottom = np.zeros(len(t))
    for split, color in zip(["train", "val", "test"], PALETTE):
        ax.bar(t.index, t[split], bottom=bottom, label=split, color=color, edgecolor="white", zorder=3)
        bottom += t[split].values
    ax.set_ylabel("Number of images")
    ax.set_title(f"NEU-DET split composition by defect class (seed {seed})", fontsize=10.5, fontweight="normal")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    save(fig, out, "fig_dataset_class_distribution")


def fig_dataset_samples(index, out):
    """One image per class with its labelled boxes."""
    fig, axes = plt.subplots(2, 3, figsize=(5.6, 4.2))
    for ax, cls in zip(axes.ravel(), CLASS_NAMES):
        row = index[index["image_id"] == f"{cls}_110"].iloc[0]
        ax.imshow(Image.open(row["image_path"]).convert("RGB"))
        for (x0, y0, x1, y1) in parse_voc_xml(row["xml_path"])[0]:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", linewidth=1.5))
        ax.set_title(cls.replace("_", " ").capitalize(), fontsize=9, fontweight="normal", pad=3)
        ax.axis("off")
    fig.tight_layout(pad=0.4, h_pad=1.2)
    save(fig, out, "fig_dataset_samples_1col")


def fig_augmentation_examples(index, out):
    """One training image under each augmentation policy."""
    seed_everything(42)
    img = Image.open(index[index["image_id"] == "crazing_1"].iloc[0]["image_path"]).convert("RGB")
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    panels = [("original", np.asarray(img))]
    for policy in AUG_POLICIES:
        x = build_transforms(policy, train=True)(img)
        panels.append((policy, (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()))

    fig, axes = plt.subplots(1, len(panels), figsize=(2.0 * len(panels), 2.4))
    for ax, (name, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(name, fontsize=9, fontweight="normal")
        ax.axis("off")
    fig.suptitle("Preprocessing and augmentation examples used in the experiment", fontsize=10.5)
    fig.tight_layout()
    save(fig, out, "fig_preprocessing_augmentation_examples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=ROOT / "results")
    ap.add_argument("--out", default=None, help="default <results>/figures")
    ap.add_argument("--data-root", default=DATA_ROOT)
    args = ap.parse_args()

    res = Path(args.results)
    run_root = res / "runs" if (res / "runs").exists() else res
    out = Path(args.out) if args.out else res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    set_style()

    main_dir = run_root / "main_model_comparison"
    if main_dir.exists():
        runs = load_runs(main_dir)
        fig_model_macro_f1(runs, out)
        fig_classwise_recall(runs, out)
        fig_confusion_matrices(main_dir, out)
        fig_efficiency(runs, out)
        fig_training_curves(main_dir, out)
    if (run_root / "augmentation_ablation").exists():
        fig_augmentation(load_runs(run_root / "augmentation_ablation"), out)
    if (run_root / "finetuning_ablation").exists():
        fig_finetuning(load_runs(run_root / "finetuning_ablation"), out)

    rob_csv = res / "posthoc" / "robustness" / "robustness_extended.csv"
    if rob_csv.exists():
        rob = pd.read_csv(rob_csv)
        fig_robustness_severity(rob, out)
        fig_robustness_per_corruption(rob, out)

    exp = res / "posthoc" / "explainability"
    if (exp / "gradcam_per_image.csv").exists():
        fig_gradcam_comparison(pd.read_csv(exp / "gradcam_per_image.csv"), out)
    stab_csv = exp / "stability" / "convnext_tiny" / "gradcam_stability_summary.csv"
    if stab_csv.exists():
        fig_gradcam_stability(pd.read_csv(stab_csv), out)

    fig_class_distribution(out)
    if Path(args.data_root).exists():
        index = index_dataset(args.data_root)
        fig_dataset_samples(index, out)
        fig_augmentation_examples(index, out)
    else:
        print(f"no dataset at {args.data_root}, skipping the dataset figures")


if __name__ == "__main__":
    main()
