import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from .config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

EVAL_TF = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(),
                     T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def parse_voc_xml(xml_path):
    """Boxes as (xmin, ymin, xmax, ymax) plus the original (width, height)."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    wh = (float(size.find("width").text), float(size.find("height").text))
    boxes = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        boxes.append(tuple(float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")))
    return boxes, wh


def scale_boxes(boxes, orig_wh, target=IMG_SIZE):
    sx, sy = target / orig_wh[0], target / orig_wh[1]
    return [(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for (x0, y0, x1, y1) in boxes]


def build_box_mask(boxes, size=IMG_SIZE):
    mask = np.zeros((size, size), dtype=bool)
    for (x0, y0, x1, y1) in boxes:
        xi0, yi0 = max(0, int(round(x0))), max(0, int(round(y0)))
        xi1, yi1 = min(size, int(round(x1))), min(size, int(round(y1)))
        mask[yi0:yi1, xi0:xi1] = True
    return mask


def box_mask_from_xml(xml_path):
    boxes, wh = parse_voc_xml(xml_path)
    boxes = scale_boxes(boxes, wh)
    return build_box_mask(boxes), boxes


def get_target_layer(model, model_name):
    if model_name == "convnext_tiny":
        return model.stages[-1]
    if model_name == "efficientnetv2_s":
        return model.conv_head
    # custom CNN: last conv layer
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.activations = out
        out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def remove(self):
        self.handle.remove()

    def __call__(self, x, class_idx=None):
        """Returns the CAM in [0, 1] at feature-map size, the class it explains and the logits."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        logits.gather(1, class_idx.view(-1, 1)).sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1))
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam, class_idx, logits


def prepare_for_cam(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def cam_for_image(cam_engine, img, device):
    """img is a PIL RGB image. Returns the 224x224 CAM, the predicted class index and the logits."""
    x = EVAL_TF(img).unsqueeze(0).to(device).requires_grad_(True)
    cam, cls, logits = cam_engine(x)
    cam = F.interpolate(cam.unsqueeze(1), size=(IMG_SIZE, IMG_SIZE),
                        mode="bilinear", align_corners=False).squeeze(1)
    c = cam[0].detach().cpu().numpy()
    c = c - c.min()
    c = c / (c.max() + 1e-8)
    return c, int(cls[0].item()), logits[0].detach().cpu()


def inside_box_ratio(cam, mask):
    """Share of the heatmap mass that falls inside the labelled boxes."""
    total = cam.sum()
    return float(cam[mask].sum() / total) if total > 0 else 0.0


def pointing_hit(cam, mask):
    """True if the hottest pixel is inside a labelled box."""
    yx = np.unravel_index(int(np.argmax(cam)), cam.shape)
    return bool(mask[yx])


def cam_pearson(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def top_pct_iou(a, b, pct=0.8):
    ma, mb = a >= np.quantile(a, pct), b >= np.quantile(b, pct)
    union = (ma | mb).sum()
    return float((ma & mb).sum() / union) if union > 0 else 0.0
