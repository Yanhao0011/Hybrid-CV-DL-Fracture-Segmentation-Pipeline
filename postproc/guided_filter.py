"""Guided Filter post-processing.

Reference:
    Chen JY, Zhou ML, Huang HW, Zhang DM, Peng ZC (2021).
    "Automated extraction and evaluation of fracture trace maps from rock
    tunnel face images via deep learning." Int J Rock Mech & Mining Sci 142:
    104745. doi:10.1016/j.ijrmms.2021.104745

He K, Sun J, Tang X (2010) "Guided image filtering" ECCV 2010 — the original
GF algorithm. Chen 2021 uses it as the final post-processing step over the
predicted crack trace map to ensure edge-preserving smoothing without losing
thin crack continuity.

We use OpenCV's optimized implementation if `cv2.ximgproc` is available
(opencv-contrib-python), otherwise fall back to a NumPy implementation.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False


def _box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    """Mean filter via integral image (NumPy fallback)."""
    k = 2 * radius + 1
    pad = np.pad(img, ((radius, radius), (radius, radius)), mode="edge")
    integral = pad.cumsum(axis=0).cumsum(axis=1)
    # use integral image to compute (k*k) box sum
    h, w = img.shape
    integral = np.pad(integral, ((1, 0), (1, 0)), constant_values=0)
    y0 = np.arange(h)
    x0 = np.arange(w)
    y1 = y0 + k
    x1 = x0 + k
    box_sum = (integral[np.ix_(y1, x1)]
               - integral[np.ix_(y0, x1)]
               - integral[np.ix_(y1, x0)]
               + integral[np.ix_(y0, x0)])
    return box_sum.astype(img.dtype) / (k * k)


def _numpy_guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Reference single-channel guided filter (slow, fallback)."""
    g = guide.astype(np.float32) / 255.0
    s = src.astype(np.float32) / 255.0
    mean_g = _box_filter(g, radius)
    mean_s = _box_filter(s, radius)
    mean_gs = _box_filter(g * s, radius)
    cov_gs = mean_gs - mean_g * mean_s
    mean_gg = _box_filter(g * g, radius)
    var_g = mean_gg - mean_g * mean_g
    a = cov_gs / (var_g + eps)
    b = mean_s - a * mean_g
    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    out = mean_a * g + mean_b
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def guided_filter(
    guide_image: np.ndarray,
    src_mask: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
) -> np.ndarray:
    """Apply Guided Filter.

    Args:
        guide_image: (H, W) or (H, W, 3) uint8 grayscale or BGR original image
        src_mask: (H, W) uint8 in [0, 255] -- the predicted crack mask
        radius: filter radius (px). 4-12 reasonable. Chen 2021 default ~8.
        eps: regularization. 1e-3 default; smaller -> sharper but more noise.

    Returns:
        (H, W) uint8 filtered mask. Threshold at 127 to obtain binary.
    """
    if guide_image.ndim == 3:
        # use grayscale of original for guide -- structure-preserving
        if _HAS_CV2:
            guide = cv2.cvtColor(guide_image, cv2.COLOR_BGR2GRAY)
        else:
            guide = guide_image.mean(axis=2).astype(np.uint8)
    else:
        guide = guide_image

    if _HAS_CV2 and hasattr(cv2, "ximgproc"):
        # use the optimised opencv-contrib implementation
        try:
            return cv2.ximgproc.guidedFilter(
                guide=guide.astype(np.uint8),
                src=src_mask.astype(np.uint8),
                radius=int(radius),
                eps=float(eps * 255 * 255),
            )
        except Exception:
            pass  # fall through to numpy

    return _numpy_guided_filter(guide, src_mask, int(radius), float(eps))


class GuidedFilterPostproc:
    """Drop-in callable that paper3_runner can use after `extract_fracture_masks`.

    Usage:
        gf = GuidedFilterPostproc(radius=8, eps=1e-3, threshold=127)
        clean = gf(original_image_bgr, clean_mask_uint8)

    The class is stateless aside from its hyper-params; safe to instantiate
    once and reuse across all views/specimens.
    """

    def __init__(self, radius: int = 8, eps: float = 1e-3, threshold: int = 127) -> None:
        self.radius = radius
        self.eps = eps
        self.threshold = threshold

    def __call__(self, guide_image: np.ndarray, src_mask: np.ndarray) -> np.ndarray:
        filtered = guided_filter(guide_image, src_mask, self.radius, self.eps)
        # re-binarise (Chen 2021 specifically thresholds the GF output)
        binary = (filtered >= self.threshold).astype(np.uint8) * 255
        return binary


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np
    guide = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    mask = (np.random.rand(64, 64) > 0.9).astype(np.uint8) * 255
    out = guided_filter(guide, mask, radius=4, eps=1e-2)
    print(f"OK filter output shape={out.shape}, dtype={out.dtype}, "
          f"unique values count={len(np.unique(out))}")
