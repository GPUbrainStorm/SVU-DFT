from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image

# deepfake detection model wrapper
class DetModel:
    # setup model with device preference (GPU or CPU)
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        # create ResNet18 backbone from scratch
        self._model = resnet18(weights=None)
        # replace final layer for binary output (real vs fake)
        self._model.fc = nn.Linear(self._model.fc.in_features, 1)
        # move model to device and prepare for inference
        self._model.to(self.device).eval()
        # standard image preprocessing pipeline
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)), # resize to expected input size
            transforms.ToTensor(),          # convert to tensor and normalize
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225]),
        ])

    # load trained weights from checkpoint
    def load_state_dict(self, sd):
        return self._model.load_state_dict(sd)
    
    # switch model to evaluation mode
    def eval(self):
        self._model.eval()
        return self

    # move model to different device
    def to(self, device: str | torch.device):
        self.device = torch.device(device)
        self._model.to(self.device)
        return self

    # run model on face crops and return probabilities
    @torch.no_grad()
    def predict_crops(self, crops_bgr: list[np.ndarray]) -> list[float]:
        if not crops_bgr:
            return []
        # convert BGR crops to RGB and preprocess
        imgs = []
        for bgr in crops_bgr:
            rgb = bgr[:, :, ::-1]  # BGR to RGB
            img = Image.fromarray(rgb)
            imgs.append(self.tf(img))

        # batch all images together
        x = torch.stack(imgs, dim=0).to(self.device, non_blocking=True)
        # get model predictions
        logits = self._model(x).squeeze(1)         # [N]
        probs = torch.sigmoid(logits).float().cpu().numpy().tolist()
        # convert to list of probabilities
        return [float(p) for p in probs]
