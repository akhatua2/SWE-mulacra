"""Image similarity scoring between rendered conditions and ground truth.

Metrics:
- SSIM (structural similarity): higher = more similar, range [-1, 1]
- pixel_diff_pct: fraction of pixels that differ in the compared region

Alignment strategy:
  Screenshots share the same width (same viewport) but can vary in height
  because the component may render more or fewer rows.  We top-align and
  compare the first min(h_gt, h_cand) rows at native resolution — no
  rescaling — so pixel offsets are never introduced by interpolation.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from PIL import Image


def _load_gray(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Load image as normalised float64 grayscale, optionally rescaling."""
    img = Image.open(path).convert("L")
    if size:
        img = img.resize(size, Image.LANCZOS)
    return np.array(img, dtype=np.float64) / 255.0


def _load_gray_native(path: Path) -> np.ndarray:
    """Load at native resolution — no rescaling."""
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.float64) / 255.0


def ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(img_a, img_b, data_range=1.0))


def pixel_diff_pct(img_a: np.ndarray, img_b: np.ndarray, tol: float = 0.02) -> float:
    return float(np.mean(np.abs(img_a - img_b) > tol))


def _align(gt: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-align two arrays that share the same width but may differ in height.

    If the candidate is taller, we crop it from the top to match GT — this
    preserves the actual pixel positions without any interpolation artifacts.
    If GT is taller, we pad the candidate with white (1.0) at the bottom.
    """
    h_gt, w_gt = gt.shape
    h_cand, w_cand = cand.shape

    if w_gt != w_cand:
        # Different widths: fall back to rescaling to GT size
        from PIL import Image as _PIL
        cand_img = _PIL.fromarray((cand * 255).astype(np.uint8), "L")
        cand = np.array(
            cand_img.resize((w_gt, h_gt), _PIL.LANCZOS), dtype=np.float64
        ) / 255.0
        return gt, cand

    if h_cand >= h_gt:
        # Candidate is taller or equal: crop to GT height
        return gt, cand[:h_gt, :]
    else:
        # GT is taller: pad candidate with white
        pad = np.ones((h_gt - h_cand, w_gt), dtype=np.float64)
        return gt, np.vstack([cand, pad])


def compare_to_ground_truth(
    ground_truth_png: Path,
    candidate_png: Path,
) -> dict[str, float]:
    """Compare candidate render to ground truth using top-aligned native resolution.

    Returns SSIM and pixel_diff_pct.  Both images are compared at their native
    pixel resolution (no scaling) after top-aligning and cropping/padding heights.
    """
    gt   = _load_gray_native(ground_truth_png)
    cand = _load_gray_native(candidate_png)
    gt, cand = _align(gt, cand)
    s = ssim(gt, cand)
    p = pixel_diff_pct(gt, cand)
    return {"ssim": round(s, 4), "pixel_diff_pct": round(p, 4)}


def diff_heatmap(
    ground_truth_png: Path,
    candidate_png: Path,
    amplify: float = 4.0,
) -> np.ndarray:
    """Return an amplified uint8 grayscale pixel-diff image at GT resolution."""
    gt   = _load_gray_native(ground_truth_png)
    cand = _load_gray_native(candidate_png)
    gt, cand = _align(gt, cand)
    diff = np.abs(gt - cand)
    return (diff * amplify * 255).clip(0, 255).astype(np.uint8)
