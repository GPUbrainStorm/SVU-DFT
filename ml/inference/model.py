# ml/inference/model.py
from __future__ import annotations
from typing import List
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms

# standard image preprocessing for ResNet models
_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# convert BGR image to RGB PIL format for processing
def _to_rgb_pil(bgr: np.ndarray) -> Image.Image:

    if bgr is None:
        raise ValueError("crop is None")
    arr = np.asarray(bgr)
    # handle grayscale images
    if arr.ndim == 2:                           # gray -> BGR
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"unexpected crop shape {arr.shape} (expect HxWx3/4)")
    # ensure image is in correct byte range
    if arr.dtype != np.uint8:
        # bring values to valid uint8 range
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    # remove alpha channel if present
    if arr.shape[2] == 4:                       # BGRA -> BGR (drop alpha)
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)

    # convert from BGR to RGB color space
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

# run model on multiple face crops and return raw logits
def logits_crops(model: torch.nn.Module,
                 crops_bgr: List[np.ndarray],
                 device: torch.device | str = "cpu") -> torch.Tensor:

    # handle empty input
    if not crops_bgr:
        # return empty tensor when no crops provided
        return torch.empty(0)

    # preprocess all valid crops
    xs = []
    bad = 0
    for i, c in enumerate(crops_bgr):
        try:
            pil = _to_rgb_pil(c)
            xs.append(_TF(pil))
        except Exception as e:
            bad += 1
            # log problematic crops for debugging
            print(f"[warn] skipped invalid crop #{i}: {e}")

    if not xs:
        raise ValueError("no valid crops after preprocessing")

    # batch process all crops through the model
    x = torch.stack(xs, dim=0).to(device, non_blocking=True)
    with torch.no_grad():
        logits = model(x).squeeze(1)  # [N]
    return logits  # caller can apply sigmoid if needed