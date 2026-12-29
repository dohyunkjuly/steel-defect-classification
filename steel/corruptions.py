import io

import numpy as np
import torchvision.transforms as T
from PIL import Image, ImageEnhance, ImageFilter

from .config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

CORRUPTIONS = ["gaussian_noise", "blur", "low_contrast", "brightness_down", "jpeg"]
SEVERITIES = [1, 2, 3]

# value per severity level
NOISE_STD = {1: 10.0, 2: 25.0, 3: 50.0}
BLUR_RADIUS = {1: 1.0, 2: 2.0, 3: 3.0}
CONTRAST = {1: 0.75, 2: 0.5, 3: 0.3}
BRIGHTNESS = {1: 0.75, 2: 0.5, 3: 0.3}
JPEG_QUALITY = {1: 50, 2: 30, 3: 15}


def add_noise(img, std):
    arr = np.asarray(img).astype(np.float32)
    arr = arr + np.random.normal(0.0, std, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def jpeg_compress(img, quality):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def corrupt(img, corruption, severity):
    if corruption == "clean":
        return img
    if corruption == "gaussian_noise":
        return add_noise(img, NOISE_STD[severity])
    if corruption == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS[severity]))
    if corruption == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(CONTRAST[severity])
    if corruption == "brightness_down":
        return ImageEnhance.Brightness(img).enhance(BRIGHTNESS[severity])
    if corruption == "jpeg":
        return jpeg_compress(img, JPEG_QUALITY[severity])
    raise ValueError(f"unknown corruption: {corruption!r}")


class Corrupt:
    # a class instead of a lambda so DataLoader workers can pickle it
    def __init__(self, corruption, severity):
        self.corruption = corruption
        self.severity = severity

    def __call__(self, img):
        return corrupt(img, self.corruption, self.severity)


def build_corrupt_transform(corruption, severity):
    """Same as the test transform, with the corruption applied after the resize."""
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        Corrupt(corruption, severity),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
