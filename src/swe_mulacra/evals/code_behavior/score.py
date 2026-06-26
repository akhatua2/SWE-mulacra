"""Image similarity scoring between rendered conditions and ground truth.

Metrics:
- SSIM (structural similarity): higher = more similar, range [-1, 1]
- pixel_diff_pct: fraction of pixels that differ after resizing to same dims
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from PIL import Image


def _load_gray(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.open(path).convert("L")
    if size:
        img = img.resize(size, Image.LANCZOS)
    return np.array(img, dtype=np.float64) / 255.0


def ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute SSIM between two grayscale arrays (values in [0,1])."""
    from skimage.metrics import structural_similarity
    return float(structural_similarity(img_a, img_b, data_range=1.0))


def pixel_diff_pct(img_a: np.ndarray, img_b: np.ndarray, tol: float = 0.02) -> float:
    return float(np.mean(np.abs(img_a - img_b) > tol))


def compare_to_ground_truth(
    ground_truth_png: Path,
    candidate_png: Path,
) -> dict[str, float]:
    """Return SSIM and pixel_diff_pct between candidate and ground truth."""
    gt = _load_gray(ground_truth_png)
    h, w = gt.shape
    cand = _load_gray(candidate_png, size=(w, h))
    s = ssim(gt, cand)
    p = pixel_diff_pct(gt, cand)
    return {"ssim": round(s, 4), "pixel_diff_pct": round(p, 4)}
