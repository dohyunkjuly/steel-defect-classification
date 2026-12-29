import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "splits"
DATA_ROOT = ROOT / "data" / "NEU-DET"

# label order used in training, do not reorder
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

MODEL_NAMES = ["custom_cnn", "efficientnetv2_s", "convnext_tiny"]
MODEL_LABELS = {"custom_cnn": "Custom CNN", "efficientnetv2_s": "EfficientNetV2-S",
                "convnext_tiny": "ConvNeXt-Tiny"}
SEEDS = [42, 123, 2026]

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def run_name(model, aug, strategy, seed):
    return f"{model}__{aug}__{strategy}__seed{seed}"
