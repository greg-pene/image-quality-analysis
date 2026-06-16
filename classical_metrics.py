"""Classical no-reference image quality metrics computed from pixel data."""
from __future__ import annotations

import numpy as np
from PIL import Image
from dataclasses import dataclass


@dataclass
class ClassicalMetrics:
    sharpness: float        # Laplacian variance (higher = sharper)
    sharpness_score: float  # normalised 0-10
    noise: float            # estimated std dev of noise
    noise_score: float      # normalised 0-10 (higher = less noise)
    exposure_mean: float    # mean luminance 0-255
    underexposed_pct: float # % pixels below 30
    overexposed_pct: float  # % pixels above 225
    exposure_score: float   # 0-10 (10 = well exposed)
    contrast: float         # std dev of luminance
    contrast_score: float   # 0-10
    colorfulness: float     # Hasler & Süsstrunk metric
    colorfulness_score: float  # 0-10
    dominant_colors: list[str]  # top-3 hex colors


def _to_gray(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("L"), dtype=np.float32)


def _to_rgb(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"), dtype=np.float32)


def _sharpness(gray: np.ndarray) -> tuple[float, float]:
    from scipy.ndimage import laplace
    lap = laplace(gray)
    raw = float(lap.var())
    # Typical range after 512px resize: ~10 (blurry) to ~600+ (very sharp)
    score = min(10.0, raw / 50.0)
    return round(raw, 2), round(score, 2)


def _noise(gray: np.ndarray) -> tuple[float, float]:
    from skimage.restoration import estimate_sigma
    sigma = estimate_sigma(gray / 255.0, average_sigmas=True)
    raw = float(sigma * 255)
    # sigma ~0 = no noise, ~20+ = very noisy
    score = max(0.0, min(10.0, 10.0 - raw / 2.5))
    return round(raw, 2), round(score, 2)


def _exposure(gray: np.ndarray) -> tuple[float, float, float, float]:
    mean = float(gray.mean())
    under = float((gray < 30).mean() * 100)
    over  = float((gray > 225).mean() * 100)
    # Ideal mean ~110-145; penalise for clipping
    mean_score = max(0.0, 10.0 - abs(mean - 127.5) / 12.75)
    clip_penalty = min(10.0, (under + over) / 2.0)
    score = max(0.0, mean_score - clip_penalty)
    return round(mean, 2), round(under, 2), round(over, 2), round(score, 2)


def _contrast(gray: np.ndarray) -> tuple[float, float]:
    raw = float(gray.std())
    # Good contrast: std ~50-80; flat or blown-out < 20 or > 100
    score = min(10.0, raw / 7.5) if raw < 75 else max(0.0, 10.0 - (raw - 75) / 10.0)
    return round(raw, 2), round(score, 2)


def _colorfulness(rgb: np.ndarray) -> tuple[float, float]:
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rg = R - G
    yb = 0.5 * (R + G) - B
    raw = float(np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))
    # Hasler & Süsstrunk: < 15 not colorful, 15-33 slightly, 33-45 mod, 45-59 quite, >59 highly
    score = min(10.0, raw / 7.0)
    return round(raw, 2), round(score, 2)


def _dominant_colors(rgb: np.ndarray, k: int = 3) -> list[str]:
    pixels = rgb.reshape(-1, 3)
    # Simple k-means++ via numpy (no sklearn needed)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pixels), k, replace=False)
    centers = pixels[idx].copy()
    for _ in range(20):
        dists = np.linalg.norm(pixels[:, None] - centers[None], axis=2)
        labels = dists.argmin(axis=1)
        new_centers = np.array([pixels[labels == i].mean(axis=0) if (labels == i).any() else centers[i] for i in range(k)])
        if np.allclose(centers, new_centers, atol=1):
            break
        centers = new_centers
    counts = [(labels == i).sum() for i in range(k)]
    order = sorted(range(k), key=lambda i: -counts[i])
    return [f"#{int(centers[i][0]):02x}{int(centers[i][1]):02x}{int(centers[i][2]):02x}" for i in order]


def compute(img: Image.Image) -> ClassicalMetrics:
    from scipy.ndimage import laplace  # ensure scipy available
    img_small = img.copy()
    img_small.thumbnail((512, 512))
    gray = _to_gray(img_small)
    rgb  = _to_rgb(img_small)

    sharpness, sharpness_score   = _sharpness(gray)
    noise, noise_score           = _noise(gray)
    exp_mean, under, over, exp_score = _exposure(gray)
    contrast, contrast_score     = _contrast(gray)
    colorfulness, color_score    = _colorfulness(rgb)
    colors                       = _dominant_colors(rgb)

    return ClassicalMetrics(
        sharpness=sharpness, sharpness_score=sharpness_score,
        noise=noise, noise_score=noise_score,
        exposure_mean=exp_mean, underexposed_pct=under, overexposed_pct=over, exposure_score=exp_score,
        contrast=contrast, contrast_score=contrast_score,
        colorfulness=colorfulness, colorfulness_score=color_score,
        dominant_colors=colors,
    )
