from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.torch_load_compat import legacy_torch_load_for_trusted_checkpoints


class ReIDEmbedder:
    def __init__(
        self,
        model_name: str,
        model_path: str | Path,
        device: str,
        image_size: list[int] | tuple[int, int],
        embedding_dim: int = 512,
    ) -> None:
        try:
            from torchreid.utils import FeatureExtractor
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Missing dependency `torchreid`. Install it before running Deep-EIoU with ReID."
            ) from exc

        self.device = torch.device(device)
        self.embedding_dim = int(embedding_dim)
        self.height = int(image_size[0])
        self.width = int(image_size[1])
        with legacy_torch_load_for_trusted_checkpoints():
            self.extractor = FeatureExtractor(
                model_name=model_name,
                model_path=str(model_path),
                device=str(self.device),
            )
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    def empty(self) -> np.ndarray:
        return np.empty((0, self.embedding_dim), dtype=np.float32)

    def embed_crops(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return self.empty()

        tensors = []
        for crop in crops_bgr:
            if crop is None or crop.size == 0:
                crop = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(crop_rgb, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            image = resized.astype(np.float32) / 255.0
            image = (image - self.mean) / self.std
            tensors.append(torch.from_numpy(image.transpose(2, 0, 1)))

        batch = torch.stack(tensors, dim=0).to(self.device, non_blocking=True).float()
        with torch.no_grad():
            embeddings = self.extractor(batch)
            if not torch.is_tensor(embeddings):
                embeddings = torch.as_tensor(embeddings, device=self.device)
            embeddings = F.normalize(embeddings.float(), p=2, dim=1)
        return embeddings.detach().cpu().numpy().astype(np.float32)
