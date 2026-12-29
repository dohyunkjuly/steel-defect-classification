# label order used in training
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

# shown in the tutorial
CLASS_INFO = {
    "crazing": "Fine network of hairline cracks spread across the surface.",
    "inclusion": "Embedded foreign material showing as dark irregular streaks.",
    "patches": "Large irregular bright/dark blotches over a region.",
    "pitted_surface": "Clusters of small pits and dimples scattered around.",
    "rolled-in_scale": "Oxide scale pressed into the surface during rolling.",
    "scratches": "Long, thin straight lines from mechanical scraping.",
}

# shown in the model picker
MODEL_INFO = {
    "custom_cnn": {
        "label": "Custom CNN",
        "desc": "Lightweight 4-block CNN trained from scratch (1.2M params).",
    },
    "convnext_tiny": {
        "label": "ConvNeXt-Tiny",
        "desc": "ImageNet-pretrained ConvNeXt-Tiny, fully fine-tuned (28M params).",
    },
    "efficientnetv2_s": {
        "label": "EfficientNetV2-S",
        "desc": "ImageNet-pretrained EfficientNetV2-S, fully fine-tuned (20M params).",
    },
}
