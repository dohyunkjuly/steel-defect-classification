import re
from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .config import (BATCH_SIZE, CLASS_NAMES, CLASS_TO_IDX, DATA_ROOT, IMAGENET_MEAN,
                     IMAGENET_STD, IMG_SIZE, NUM_WORKERS, SPLIT_DIR)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
AUG_POLICIES = ["none", "light", "moderate", "strong"]


def _norm_key(s):
    return s.strip().lower().replace("-", "").replace("_", "").replace(" ", "")


_CANON = {_norm_key(c): c for c in CLASS_NAMES}


def infer_class(path):
    """Class name from a parent folder or from the file name (crazing_1 -> crazing)."""
    path = Path(path)
    for part in reversed(path.parts):
        k = _norm_key(part)
        if k in _CANON:
            return _CANON[k]
    stem = path.stem
    m = re.match(r"^(.*?)[ _-]?\d+$", stem)
    k = _norm_key(m.group(1) if m else stem)
    if k in _CANON:
        return _CANON[k]
    nk = _norm_key(stem)
    for c in CLASS_NAMES:
        if nk.startswith(_norm_key(c)):
            return c
    return None


def index_dataset(data_root=DATA_ROOT):
    """One row per image: image_id, image_path, xml_path, class_name."""
    data_root = Path(data_root)
    images = [p for p in data_root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if not images:
        raise FileNotFoundError(f"no images under {data_root}, see README for the dataset")
    xml_by_stem = {p.stem: p for p in data_root.rglob("*.xml")}

    rows = []
    for img in sorted(images):
        xml = xml_by_stem.get(img.stem)
        rows.append({
            "image_id": img.stem,
            "image_path": str(img),
            "xml_path": str(xml) if xml is not None else None,
            "class_name": infer_class(img),
        })
    df = pd.DataFrame(rows, columns=["image_id", "image_path", "xml_path", "class_name"])
    return df.dropna(subset=["class_name"]).reset_index(drop=True)


def make_split(frame, seed):
    """Stratified 70/15/15 split, returned as a new 'split' column."""
    out = frame.reset_index(drop=True).copy()
    idx = out.index.to_numpy()
    y = out["class_name"].to_numpy()

    train_idx, test_idx = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
    # 15% of the whole set is 0.15/0.85 of what is left
    train_idx, val_idx = train_test_split(
        train_idx, test_size=0.15 / 0.85,
        stratify=out.loc[train_idx, "class_name"], random_state=seed,
    )

    out["split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"
    return out


def load_split(seed, data_root=DATA_ROOT, split_dir=SPLIT_DIR):
    """Read the saved split for a seed and attach the local image/xml paths."""
    split = pd.read_csv(Path(split_dir) / f"split_seed_{seed}.csv")
    index = index_dataset(data_root)[["image_id", "image_path", "xml_path"]]
    frame = split.merge(index, on="image_id", how="left")
    missing = frame["image_path"].isna().sum()
    if missing:
        raise FileNotFoundError(f"{missing} images from the split are missing under {data_root}")
    return frame[["image_id", "image_path", "xml_path", "class_name", "split"]]


def build_transforms(policy="none", train=True):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    # val/test never get augmented
    if not train:
        return T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), norm])

    if policy == "none":
        aug = [T.Resize((IMG_SIZE, IMG_SIZE))]
    elif policy == "light":
        aug = [
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=5),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    elif policy == "moderate":
        aug = [
            T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.2),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    elif policy == "strong":
        aug = [
            T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=30),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),
            T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3),
        ]
    else:
        raise ValueError(f"unknown augmentation policy: {policy!r}")

    tail = [T.ToTensor(), norm]
    if policy == "strong":
        tail.append(T.RandomErasing(p=0.25))  # works on tensors
    return T.Compose(aug + tail)


class NEUDataset(Dataset):
    def __init__(self, frame, split, transform, return_meta=False):
        self.df = frame[frame["split"] == split].reset_index(drop=True)
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = Image.open(row["image_path"]).convert("RGB")
        x = self.transform(image)
        y = CLASS_TO_IDX[row["class_name"]]
        if self.return_meta:
            return x, y, {"image_id": row["image_id"]}
        return x, y


def make_loader(frame, split, transform, shuffle=False, return_meta=False,
                batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    ds = NEUDataset(frame, split, transform, return_meta=return_meta)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


def build_dataloaders(frame, policy="none", batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    eval_tf = build_transforms(train=False)
    kw = dict(batch_size=batch_size, num_workers=num_workers)
    train_dl = make_loader(frame, "train", build_transforms(policy, train=True), shuffle=True, **kw)
    val_dl = make_loader(frame, "val", eval_tf, **kw)
    return train_dl, val_dl
