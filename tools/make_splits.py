"""Rebuild the stratified 70/15/15 splits from the dataset folder.

The splits used in the paper are already in data/splits, so this is only
needed to check them or to make a split for a new seed.

    python -m tools.make_splits --seeds 42 123 2026
"""
import argparse
from pathlib import Path

from steel.config import CLASS_NAMES, DATA_ROOT, SEEDS, SPLIT_DIR
from steel.data import index_dataset, make_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--out", default=SPLIT_DIR)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    df = index_dataset(args.data_root)
    counts = df["class_name"].value_counts().reindex(CLASS_NAMES)
    print(f"{len(df)} images")
    print(counts.to_string())
    if len(df) != 1800 or not (counts == 300).all():
        print("warning: expected 1800 images, 300 per class")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        split = make_split(df, seed)
        path = out / f"split_seed_{seed}.csv"
        split[["image_id", "class_name", "split"]].to_csv(path, index=False)
        sizes = split["split"].value_counts()
        print(f"seed {seed}: train {sizes['train']} | val {sizes['val']} | test {sizes['test']} -> {path}")


if __name__ == "__main__":
    main()
