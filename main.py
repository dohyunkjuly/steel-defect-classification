"""Train every run listed in a config file.

    python main.py --config configs/main_comparison.yaml
"""
import argparse
from itertools import product

import pandas as pd

from steel.config import ROOT, get_device, load_config
from steel.engine import run_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", default=None, help="folder with the NEU-DET images (default data/NEU-DET)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(args.device)
    out_root = ROOT / "runs" / cfg["name"]
    models = args.models or cfg["models"]
    seeds = args.seeds or cfg["seeds"]
    print(f"device: {device} | output: {out_root}")

    rows = []
    for model, aug, strategy, seed in product(models, cfg["augmentations"], cfg["strategies"], seeds):
        m = run_experiment(model, seed, aug, strategy, cfg["train"], out_root, device,
                           data_root=args.data_root)
        rows.append({
            "model": m["model"], "augmentation": m["augmentation"], "strategy": m["strategy"],
            "seed": m["seed"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"], "latency_ms": m["inference_latency_ms_bs1"],
            "size_mb": m["model_size_mb"], "total_params": m["total_params"],
            "trainable_params": m["trainable_params"], "train_time_sec": m["train_time_sec"],
            "best_epoch": m["best_epoch"], "epochs_trained": m["epochs_trained"],
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "summary.csv", index=False)
    print(summary.groupby(["model", "augmentation", "strategy"])[["accuracy", "macro_f1"]]
          .agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
