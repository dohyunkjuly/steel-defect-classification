import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from .config import CLASS_NAMES, IDX_TO_CLASS, IMG_SIZE, NUM_CLASSES, run_name, seed_everything
from .data import build_dataloaders, build_transforms, load_split, make_loader
from .models import build_model, count_parameters, set_finetune_strategy


@torch.no_grad()
def evaluate(model, loader, device, criterion=None, use_amp=False):
    """Run the model over a loader. Returns loss, y_true, y_pred, y_prob, image ids."""
    model.eval()
    ys, preds, probs, ids = [], [], [], []
    total_loss, n = 0.0, 0
    for batch in loader:
        xb, yb = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(xb)
            if criterion is not None:
                total_loss += criterion(out, yb).item() * xb.size(0)
                n += xb.size(0)
        p = torch.softmax(out.float(), dim=1)
        preds.append(p.argmax(1).cpu().numpy())
        probs.append(p.cpu().numpy())
        ys.append(yb.cpu().numpy())
        if len(batch) == 3:
            ids.extend(list(batch[2]["image_id"]))

    loss = total_loss / max(n, 1) if criterion is not None else None
    return loss, np.concatenate(ys), np.concatenate(preds), np.concatenate(probs), ids


def compute_metrics(y_true, y_pred):
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    per_class = {
        CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                         "f1": float(f[i]), "support": int(sup[i])}
        for i in range(NUM_CLASSES)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class": per_class,
    }


@torch.no_grad()
def measure_latency(model, device, n_warmup=10, n_runs=50):
    """Mean forward time for one image, in ms."""
    model.eval()
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    for _ in range(n_warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000.0


def train_model(model, train_dl, val_dl, device, cfg, lr, ckpt_path):
    use_amp = device.type == "cuda"
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg["sched_factor"], patience=cfg["sched_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_epoch, best_state, no_improve = -1.0, -1, None, 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        running, n = 0.0, 0
        for xb, yb in train_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(xb)
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * xb.size(0)
            n += xb.size(0)
        train_loss = running / max(n, 1)

        val_loss, y_true, y_pred, _, _ = evaluate(model, val_dl, device, criterion, use_amp)
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        scheduler.step(val_f1)
        lr_now = optimizer.param_groups[0]["lr"]

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "val_macro_f1": val_f1, "lr": lr_now})

        # model selection and early stopping both use val macro-F1
        if val_f1 > best_f1 + 1e-4:
            best_f1, best_epoch, no_improve = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, ckpt_path)
        else:
            no_improve += 1

        print(f"  epoch {epoch:>3}/{cfg['max_epochs']} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f} | "
              f"lr {lr_now:.2e}{'  *' if best_epoch == epoch else ''}")

        if no_improve >= cfg["patience"]:
            print(f"  early stop at epoch {epoch}, best val_f1 {best_f1:.4f} (epoch {best_epoch})")
            break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, train_time, best_epoch, best_f1


def run_experiment(model_name, seed, aug, strategy, cfg, out_root, device,
                   data_root=None):
    """Train one model on one split and write metrics, history and test predictions."""
    name = run_name(model_name, aug, strategy, seed)
    run_dir = Path(out_root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        print(f"[skip] {name}")
        return json.loads(metrics_path.read_text())

    print(f"[run ] {name}")
    seed_everything(seed)
    frame = load_split(seed, data_root) if data_root else load_split(seed)
    train_dl, val_dl = build_dataloaders(frame, policy=aug)
    test_dl = make_loader(frame, "test", build_transforms(train=False), return_meta=True)

    model = build_model(model_name, pretrained=(model_name != "custom_cnn"))
    set_finetune_strategy(model, strategy)
    lr = cfg["lr"].get(model_name, 3e-4)

    model, history, train_time, best_epoch, best_val_f1 = train_model(
        model, train_dl, val_dl, device, cfg, lr, run_dir / "best.pt")

    _, y_true, y_pred, y_prob, ids = evaluate(model, test_dl, device, use_amp=device.type == "cuda")
    m = compute_metrics(y_true, y_pred)
    latency_ms = measure_latency(model, device)
    size_mb = os.path.getsize(run_dir / "best.pt") / (1024 * 1024)

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    pd.DataFrame({
        "image_id": ids,
        "true_label": y_true,
        "pred_label": y_pred,
        "true_class": [IDX_TO_CLASS[int(i)] for i in y_true],
        "pred_class": [IDX_TO_CLASS[int(i)] for i in y_pred],
        "confidence": y_prob.max(axis=1),
    }).to_csv(run_dir / "test_predictions.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(cm, index=[f"true_{c}" for c in CLASS_NAMES],
                 columns=[f"pred_{c}" for c in CLASS_NAMES]).to_csv(run_dir / "confusion_matrix.csv")

    metrics = {
        "run_name": name, "model": model_name, "augmentation": aug,
        "strategy": strategy, "seed": seed,
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
        "weighted_f1": m["weighted_f1"], "per_class": m["per_class"],
        "train_time_sec": float(train_time), "epochs_trained": len(history),
        "best_epoch": int(best_epoch), "best_val_macro_f1": float(best_val_f1),
        "inference_latency_ms_bs1": float(latency_ms),
        "model_size_mb": float(size_mb),
        "total_params": int(count_parameters(model)),
        "trainable_params": int(count_parameters(model, trainable_only=True)),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"[done] {name}: acc {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | "
          f"{latency_ms:.2f} ms | {size_mb:.1f} MB | {train_time:.0f}s")
    return metrics
