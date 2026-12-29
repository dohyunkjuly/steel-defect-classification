from pathlib import Path

import timm
import torch
import torch.nn as nn

from .config import NUM_CLASSES


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, kernel_size=3, padding=1),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Small 4-block CNN trained from scratch, used as the baseline."""

    def __init__(self, num_classes=NUM_CLASSES, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def get_classifier(self):
        # same name as timm so the fine-tuning code can treat all models alike
        return self.classifier[-1]


def build_model(name, num_classes=NUM_CLASSES, pretrained=True):
    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes)
    if name == "efficientnetv2_s":
        return timm.create_model("tf_efficientnetv2_s", pretrained=pretrained, num_classes=num_classes)
    if name == "convnext_tiny":
        return timm.create_model("convnext_tiny", pretrained=pretrained, num_classes=num_classes)
    raise ValueError(f"unknown model: {name!r}")


def load_checkpoint(name, path, device="cpu"):
    model = build_model(name, pretrained=False)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def set_finetune_strategy(model, strategy="full", partial_fraction=0.30):
    """frozen: head only, partial: last 30% of the parameter tensors + head, full: everything."""
    # the custom CNN has no pretrained weights so it is always trained fully
    if isinstance(model, CustomCNN):
        for p in model.parameters():
            p.requires_grad = True
        return model

    head_ids = {id(p) for p in model.get_classifier().parameters()}
    named = list(model.named_parameters())

    if strategy == "full":
        for _, p in named:
            p.requires_grad = True
    elif strategy == "frozen":
        for _, p in named:
            p.requires_grad = id(p) in head_ids
    elif strategy == "partial":
        # named_parameters() goes from input to output
        cutoff = int(len(named) * (1.0 - partial_fraction))
        for i, (_, p) in enumerate(named):
            p.requires_grad = (i >= cutoff) or (id(p) in head_ids)
    else:
        raise ValueError(f"unknown strategy: {strategy!r}")
    return model


def count_parameters(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def find_weights(name, seed, weights_dir):
    """pretrained/<model>_seed<seed>.pt, or a best.pt inside a training run folder."""
    weights_dir = Path(weights_dir)
    for p in (weights_dir / f"{name}_seed{seed}.pt",
              weights_dir / f"{name}__moderate__full__seed{seed}" / "best.pt"):
        if p.exists():
            return p
    return None
