"""Model definitions and weight loading.

Kept separate from the training code so the backend can be deployed on its own
(only torch and timm are needed). Weights are read from ../../pretrained, or
from MODELS_DIR if it is set.
"""
import os
from functools import lru_cache
from pathlib import Path

import timm
import torch
import torch.nn as nn

from labels import CLASSES

MODELS_DIR = Path(os.environ.get("MODELS_DIR") or Path(__file__).resolve().parents[2] / "pretrained")

# the checkpoint served for each model
WEIGHTS = {
    "custom_cnn": "custom_cnn_seed42.pt",
    "convnext_tiny": "convnext_tiny_seed42.pt",
    "efficientnetv2_s": "efficientnetv2_s_seed123.pt",
}
TIMM_NAMES = {"convnext_tiny": "convnext_tiny", "efficientnetv2_s": "tf_efficientnetv2_s"}


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    # same layers as steel/models.py
    def __init__(self, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name):
    if name == "custom_cnn":
        return CustomCNN(len(CLASSES))
    return timm.create_model(TIMM_NAMES[name], pretrained=False, num_classes=len(CLASSES))


@lru_cache(maxsize=None)
def load_model(name):
    path = MODELS_DIR / WEIGHTS[name]
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found in {MODELS_DIR}, see the README for the download links")
    model = build_model(name)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
