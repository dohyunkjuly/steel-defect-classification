"""Test the trained models on corrupted test images (noise, blur, low contrast,
darker images, JPEG compression), three severity levels each.

    python -m tools.eval_robustness --weights-dir pretrained
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from steel.config import MODEL_NAMES, ROOT, SEEDS, get_device, seed_everything
from steel.corruptions import CORRUPTIONS, SEVERITIES, build_corrupt_transform
from steel.data import load_split, make_loader
from steel.engine import evaluate
from steel.models import find_weights, load_checkpoint

NOISE_REPS = 3  # noise is random, so average a few passes


def eval_condition(model, frame, corruption, severity, device):
    loader = make_loader(frame, "test", build_corrupt_transform(corruption, severity))
    _, y_true, y_pred, _, _ = evaluate(model, loader, device)
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=ROOT / "pretrained")
    ap.add_argument("--out", default=ROOT / "runs" / "posthoc" / "robustness")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name in args.models:
        for seed in args.seeds:
            weights = find_weights(model_name, seed, args.weights_dir)
            if weights is None:
                print(f"no weights for {model_name} seed {seed}, skipping")
                continue
            model = load_checkpoint(model_name, weights, device)
            frame = load_split(seed, args.data_root) if args.data_root else load_split(seed)
            seed_everything(seed)

            acc, f1 = eval_condition(model, frame, "clean", 0, device)
            rows.append(dict(model=model_name, seed=seed, corruption="clean",
                             severity=0, accuracy=acc, macro_f1=f1, n_reps=1))

            for corruption in CORRUPTIONS:
                for sev in SEVERITIES:
                    reps = NOISE_REPS if corruption == "gaussian_noise" else 1
                    res = [eval_condition(model, frame, corruption, sev, device) for _ in range(reps)]
                    acc = float(np.mean([r[0] for r in res]))
                    f1 = float(np.mean([r[1] for r in res]))
                    rows.append(dict(model=model_name, seed=seed, corruption=corruption,
                                     severity=sev, accuracy=acc, macro_f1=f1, n_reps=reps))
            print(f"done: {model_name} seed {seed}")

    if not rows:
        raise SystemExit(f"no checkpoints found in {args.weights_dir} for seeds {args.seeds}")

    rob = pd.DataFrame(rows)
    # drop compared with the clean test set of the same model and seed
    clean = (rob[rob["corruption"] == "clean"][["model", "seed", "accuracy", "macro_f1"]]
             .rename(columns={"accuracy": "clean_acc", "macro_f1": "clean_f1"}))
    rob = rob.merge(clean, on=["model", "seed"], how="left")
    rob["accuracy_drop"] = rob["clean_acc"] - rob["accuracy"]
    rob["macro_f1_drop"] = rob["clean_f1"] - rob["macro_f1"]
    rob.to_csv(out / "robustness_extended.csv", index=False)

    summary = (rob.groupby(["model", "corruption", "severity"])
               .agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                    macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    accuracy_drop_mean=("accuracy_drop", "mean"),
                    macro_f1_drop_mean=("macro_f1_drop", "mean"))
               .round(4).reset_index())
    summary.to_csv(out / "robustness_extended_summary.csv", index=False)

    drop = rob[rob["corruption"] != "clean"].groupby("model")["accuracy_drop"].mean()
    print("\nmean accuracy drop over all corruptions:")
    print(drop.round(4).to_string())
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
