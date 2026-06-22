from pathlib import Path
from typing import Iterable, List

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy import linalg
from torchvision.models import Inception_V3_Weights, inception_v3


def frechet_distance(features_a: np.ndarray, features_b: np.ndarray, eps: float = 1.0e-6) -> float:
    features_a = np.asarray(features_a, dtype=np.float64)
    features_b = np.asarray(features_b, dtype=np.float64)
    if len(features_a) < 2 or len(features_b) < 2:
        return float("nan")
    mu_a = np.mean(features_a, axis=0)
    mu_b = np.mean(features_b, axis=0)
    sigma_a = np.cov(features_a, rowvar=False)
    sigma_b = np.cov(features_b, rowvar=False)
    diff = mu_a - mu_b
    covmean, _ = linalg.sqrtm(sigma_a.dot(sigma_b), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_a.shape[0]) * eps
        covmean = linalg.sqrtm((sigma_a + offset).dot(sigma_b + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma_a) + np.trace(sigma_b) - 2.0 * np.trace(covmean))


class InceptionFIDExtractor:
    def __init__(self, device: str = "cuda", batch_size: int = 32) -> None:
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.batch_size = int(batch_size)
        weights = Inception_V3_Weights.DEFAULT
        self.model = inception_v3(weights=weights, aux_logits=True, transform_input=False)
        self.model.fc = nn.Identity()
        self.model.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def features_from_frames(self, frames: Iterable[np.ndarray]) -> np.ndarray:
        frames = list(frames)
        outputs: List[np.ndarray] = []
        for start in range(0, len(frames), self.batch_size):
            batch = []
            for frame in frames[start:start + self.batch_size]:
                resized = cv2.resize(frame, (299, 299), interpolation=cv2.INTER_AREA)
                tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
                batch.append(tensor)
            if not batch:
                continue
            x = torch.stack(batch, dim=0).to(self.device)
            x = (x - self.mean) / self.std
            outputs.append(self.model(x).detach().cpu().numpy())
        if not outputs:
            return np.empty((0, 2048), dtype=np.float32)
        return np.concatenate(outputs, axis=0)


class I3DFVDExtractor:
    def __init__(self, model_path: str | Path, device: str = "cuda", batch_size: int = 4) -> None:
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.batch_size = int(batch_size)
        self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()

    @torch.no_grad()
    def features_from_videos(self, videos: Iterable[np.ndarray]) -> np.ndarray:
        videos = list(videos)
        outputs: List[np.ndarray] = []
        for start in range(0, len(videos), self.batch_size):
            batch = []
            for video in videos[start:start + self.batch_size]:
                tensor = torch.from_numpy(video).permute(3, 0, 1, 2).float()
                batch.append(tensor)
            if not batch:
                continue
            x = torch.stack(batch, dim=0).to(self.device)
            feat = self.model(x, rescale=True, resize=True, return_features=True)
            outputs.append(feat.detach().cpu().numpy())
        if not outputs:
            return np.empty((0, 400), dtype=np.float32)
        return np.concatenate(outputs, axis=0)
