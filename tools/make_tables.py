"""Build the result tables of the paper from the saved run files.

    python -m tools.make_tables                    # paper results in results/
    python -m tools.make_tables --results runs     # your own runs
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from steel.config import CLASS_NAMES, MODEL_LABELS as NAMES, MODEL_NAMES, ROOT, SPLIT_DIR

AUG_ORDER = ["none", "light", "moderate", "strong"]
STRATEGY_ORDER = ["frozen", "partial", "full"]


def load_runs(folder):
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*/metrics.json"))]
    return pd.DataFrame([{
        "model": m["model"], "seed": m["seed"], "augmentation": m["augmentation"],
        "strategy": m["strategy"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
        "latency_ms": m["inference_latency_ms_bs1"], "size_mb": m["model_size_mb"],
        "total_params": m["total_params"], "trainable_params": m["trainable_params"],
        "epochs_trained": m["epochs_trained"], "per_class": m["per_class"],
    } for m in rows])


def mean_std(s, nd=4):
    # std over the three seeds (population std)
    return f"{s.mean():.{nd}f} \u00b1 {s.std(ddof=0):.{nd}f}"


def main_table(df):
    rows = []
    for m in MODEL_NAMES:
        g = df[df["model"] == m]
        if g.empty:
            continue
        rows.append({
            "Model": NAMES[m],
            "Accuracy": mean_std(g["accuracy"]),
            "Macro-F1": mean_std(g["macro_f1"]),
            "Latency (ms)": f"{g['latency_ms'].mean():.2f}",
            "Size (MB)": f"{g['size_mb'].mean():.1f}",
            "Params (M)": f"{g['total_params'].iloc[0] / 1e6:.2f}",
        })
    return pd.DataFrame(rows)


def augmentation_table(df):
    rows = []
    for aug in AUG_ORDER:
        g = df[df["augmentation"] == aug]
        if g.empty:
            continue
        rows.append({
            "Augmentation": aug,
            "Accuracy": mean_std(g["accuracy"]),
            "Macro-F1": mean_std(g["macro_f1"]),
            "Avg epochs": f"{g['epochs_trained'].mean():.1f}",
            "Latency (ms)": f"{g['latency_ms'].mean():.2f}",
        })
    return pd.DataFrame(rows)


def finetuning_table(df):
    rows = []
    for m in MODEL_NAMES:
        for strategy in STRATEGY_ORDER:
            g = df[(df["model"] == m) & (df["strategy"] == strategy)]
            if g.empty:
                continue
            rows.append({
                "Model": NAMES[m], "Strategy": strategy,
                "Macro-F1": mean_std(g["macro_f1"]),
                "Trainable params (M)": f"{g['trainable_params'].mean() / 1e6:.2f}",
                "Avg epochs": f"{g['epochs_trained'].mean():.1f}",
                "Latency (ms)": f"{g['latency_ms'].mean():.2f}",
            })
    return pd.DataFrame(rows)


def robustness_tables(rob):
    models = [m for m in MODEL_NAMES if m in rob["model"].unique()]
    f1 = rob.groupby(["model", "severity"])["macro_f1"].mean().unstack("severity").reindex(models)
    f1.columns = ["clean" if c == 0 else f"sev {int(c)}" for c in f1.columns]
    f1 = f1.round(4).rename(index=NAMES).reset_index().rename(columns={"model": "Model"})

    drop = rob[rob["corruption"] != "clean"].groupby("model")["accuracy_drop"].mean().reindex(models)
    drop = pd.DataFrame({"Model": [NAMES[m] for m in drop.index],
                         "Avg accuracy drop": [f"{v:.4f}" for v in drop.values]})
    return f1, drop


def gradcam_table(gc):
    rows = []
    for m in MODEL_NAMES:
        g = gc[gc["model"] == m]
        if g.empty:
            continue
        rows.append({"Model": NAMES[m],
                     "Inside-box ratio": mean_std(g["inside_box_ratio"]),
                     "Pointing hit rate": f"{g['pointing_hit'].mean():.4f}"})
    return pd.DataFrame(rows)


def present(df):
    return [m for m in MODEL_NAMES if m in df["model"].unique()]


def macro_f1_table(df):
    agg = df.groupby("model")["macro_f1"].agg(["mean", lambda s: s.std(ddof=0)])
    agg.columns = ["mean", "std"]
    return agg.reindex(present(df))


def recall_table(df):
    """Mean recall per model and class."""
    rows = [{"model": r.model, "class": cls, "recall": d["recall"]}
            for r in df.itertuples() for cls, d in r.per_class.items()]
    rec = pd.DataFrame(rows)
    return (rec.groupby(["model", "class"])["recall"].mean().unstack("class")
            .reindex(index=present(df), columns=CLASS_NAMES))


def confusion_matrices(run_dir):
    """Row-normalised confusion matrix per model, summed over the seeds."""
    out = {}
    for m in MODEL_NAMES:
        files = sorted(Path(run_dir).glob(f"{m}__moderate__full__seed*/confusion_matrix.csv"))
        if not files:
            continue
        total = sum(pd.read_csv(f, index_col=0).values for f in files)
        out[m] = total / total.sum(axis=1, keepdims=True)
    return out


def confusion_table(cms):
    parts = []
    for m, cm in cms.items():
        t = pd.DataFrame(cm, columns=CLASS_NAMES)
        t.insert(0, "true_class", CLASS_NAMES)
        t.insert(0, "model", NAMES[m])
        parts.append(t)
    return pd.concat(parts, ignore_index=True).round(4)


def efficiency_table(df):
    return (df.groupby("model").agg(macro_f1=("macro_f1", "mean"), latency_ms=("latency_ms", "mean"),
                                    size_mb=("size_mb", "mean")).reindex(present(df)))


def robustness_per_corruption(rob):
    long = (rob.groupby(["model", "corruption", "severity"])["macro_f1"].mean()
            .reset_index().rename(columns={"macro_f1": "macro_f1_mean"}))
    long["model"] = long["model"].map(NAMES)
    long["macro_f1_mean"] = long["macro_f1_mean"].round(4)

    wide = (rob[rob["corruption"] != "clean"]
            .groupby(["model", "corruption", "severity"])["macro_f1"].mean().round(4).unstack("severity"))
    wide.columns = [f"sev {int(c)}" for c in wide.columns]
    wide = wide.reset_index()
    wide["model"] = wide["model"].map(NAMES)
    return long, wide


def split_table(split):
    t = pd.crosstab(split["class_name"], split["split"]).reindex(CLASS_NAMES)
    t["total"] = t.sum(axis=1)
    return t.rename_axis("Class").rename_axis(None, axis=1).reset_index()


def named(df):
    return df.round(4).rename(index=NAMES).reset_index().rename(columns={"model": "Model"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=ROOT / "results")
    ap.add_argument("--out", default=None, help="default <results>/tables")
    args = ap.parse_args()

    res = Path(args.results)
    # results/ keeps the runs in results/runs, main.py writes them straight into runs/
    run_root = res / "runs" if (res / "runs").exists() else res
    out = Path(args.out) if args.out else res / "tables"
    out.mkdir(parents=True, exist_ok=True)

    tables = {}
    if (run_root / "main_model_comparison").exists():
        main_dir = run_root / "main_model_comparison"
        runs = load_runs(main_dir)
        tables["table1_main_comparison"] = main_table(runs)
        tables["table_model_macro_f1"] = named(macro_f1_table(runs))
        tables["table_classwise_recall"] = named(recall_table(runs))
        tables["table_confusion_matrices"] = confusion_table(confusion_matrices(main_dir))
        tables["table_efficiency_pareto"] = named(efficiency_table(runs))
    if (run_root / "augmentation_ablation").exists():
        tables["table2_augmentation_ablation"] = augmentation_table(load_runs(run_root / "augmentation_ablation"))
    if (run_root / "finetuning_ablation").exists():
        tables["table3_finetuning_ablation"] = finetuning_table(load_runs(run_root / "finetuning_ablation"))

    rob_csv = res / "posthoc" / "robustness" / "robustness_extended.csv"
    if rob_csv.exists():
        rob = pd.read_csv(rob_csv)
        f1, drop = robustness_tables(rob)
        long, wide = robustness_per_corruption(rob)
        tables["table4_robustness_macro_f1"] = f1
        tables["table4_robustness_accuracy_drop"] = drop
        tables["table_robustness_per_corruption"] = long
        tables["table_robustness_per_corruption_wide"] = wide

    gc_csv = res / "posthoc" / "explainability" / "gradcam_per_image.csv"
    if gc_csv.exists():
        tables["table5_gradcam_localization"] = gradcam_table(pd.read_csv(gc_csv))

    stab_csv = res / "posthoc" / "explainability" / "stability" / "convnext_tiny" / "gradcam_stability_summary.csv"
    if stab_csv.exists():
        tables["table5_gradcam_stability"] = pd.read_csv(stab_csv).round(4)

    split_csv = SPLIT_DIR / "split_seed_42.csv"
    if split_csv.exists():
        tables["dataset_class_distribution_seed42"] = split_table(pd.read_csv(split_csv))

    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}")
        print(table.to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
