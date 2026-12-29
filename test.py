"""Evaluate a checkpoint on the test split of one seed.

    python test.py --model convnext_tiny --weights pretrained/convnext_tiny_seed42.pt --seed 42
"""
import argparse
from pathlib import Path

import pandas as pd

from steel.config import CLASS_NAMES, IDX_TO_CLASS, get_device
from steel.data import build_transforms, load_split, make_loader
from steel.engine import compute_metrics, evaluate
from steel.models import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["custom_cnn", "efficientnetv2_s", "convnext_tiny"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seed", type=int, default=42, help="which split to test on")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--save", default=None, help="write per-image predictions to this csv")
    args = ap.parse_args()

    device = get_device(args.device)
    frame = load_split(args.seed, args.data_root) if args.data_root else load_split(args.seed)
    loader = make_loader(frame, "test", build_transforms(train=False), return_meta=True)
    if not Path(args.weights).exists():
        raise SystemExit(f"weights not found: {args.weights} (see the README for the download links)")
    model = load_checkpoint(args.model, args.weights, device)

    _, y_true, y_pred, y_prob, ids = evaluate(model, loader, device)
    m = compute_metrics(y_true, y_pred)

    print(f"{args.model} | seed {args.seed} | {len(y_true)} test images")
    print(f"accuracy {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | weighted-F1 {m['weighted_f1']:.4f}")
    for c in CLASS_NAMES:
        pc = m["per_class"][c]
        print(f"  {c:<16} precision {pc['precision']:.3f}  recall {pc['recall']:.3f}  f1 {pc['f1']:.3f}")

    if args.save:
        pd.DataFrame({
            "image_id": ids,
            "true_class": [IDX_TO_CLASS[int(i)] for i in y_true],
            "pred_class": [IDX_TO_CLASS[int(i)] for i in y_pred],
            "confidence": y_prob.max(axis=1),
        }).to_csv(args.save, index=False)


if __name__ == "__main__":
    main()
