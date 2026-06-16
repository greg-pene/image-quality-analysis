"""NIMA image quality scorer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from nima_model import NIMA, mean_score, std_score
from weights import get_state_dict

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Keras MobileNet uses TF-style preprocessing: pixels scaled to [-1, 1]
TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


@dataclass
class QualityResult:
    aesthetic_score: float
    aesthetic_std: float
    technical_score: float
    technical_std: float
    aesthetic_distribution: list[float]
    technical_distribution: list[float]

    def summary(self) -> str:
        def label(s: float) -> str:
            return "High" if s >= 6.5 else "Medium" if s >= 5.0 else "Low"

        return (
            f"Aesthetic : {self.aesthetic_score:.2f}/10  σ={self.aesthetic_std:.2f}  [{label(self.aesthetic_score)}]\n"
            f"Technical : {self.technical_score:.2f}/10  σ={self.technical_std:.2f}  [{label(self.technical_score)}]"
        )


class NIMAScorer:
    def __init__(self):
        self._models: dict[str, NIMA] = {}

    def _model(self, model_type: str) -> NIMA:
        if model_type not in self._models:
            m = NIMA()
            m.load_state_dict(get_state_dict(model_type))
            m.to(DEVICE).eval()
            self._models[model_type] = m
        return self._models[model_type]

    @torch.no_grad()
    def score(self, image_path: str | Path) -> QualityResult:
        img = Image.open(image_path).convert("RGB")
        t = TRANSFORM(img).unsqueeze(0).to(DEVICE)
        aes = self._model("aesthetic")(t)
        tech = self._model("technical")(t)
        return QualityResult(
            aesthetic_score=mean_score(aes).item(),
            aesthetic_std=std_score(aes).item(),
            technical_score=mean_score(tech).item(),
            technical_std=std_score(tech).item(),
            aesthetic_distribution=aes.squeeze().tolist(),
            technical_distribution=tech.squeeze().tolist(),
        )

    @torch.no_grad()
    def score_batch(self, paths: list[str | Path]) -> list[QualityResult]:
        imgs = [Image.open(p).convert("RGB") for p in paths]
        batch = torch.stack([TRANSFORM(img) for img in imgs]).to(DEVICE)
        aes = self._model("aesthetic")(batch)
        tech = self._model("technical")(batch)
        return [
            QualityResult(
                aesthetic_score=mean_score(aes[i:i+1]).item(),
                aesthetic_std=std_score(aes[i:i+1]).item(),
                technical_score=mean_score(tech[i:i+1]).item(),
                technical_std=std_score(tech[i:i+1]).item(),
                aesthetic_distribution=aes[i].tolist(),
                technical_distribution=tech[i].tolist(),
            )
            for i in range(len(paths))
        ]
