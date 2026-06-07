"""Color-aware crack detection for paper3 sandstone.

User observation: cracks are visibly darker brown/black against the lighter
brown sandstone. The existing blackhat operator works on grayscale, which
under-weights the chromatic information. By switching to **LAB colour space**
and operating on the L (lightness) channel, we get a cleaner crack signal
because:

  - LAB L is a perceptual lightness, uniform across hues
  - Local-darkness z-score is illumination-invariant within a window
  - Multi-scale local windows catch both fine (a few px) and major
    (tens of px) cracks

The output of this module is a binary crack candidate mask that should be
**unioned** with the existing rule-based output, not replace it. The
sandstone-aware patches (HSV interference suppression, ROI mask) still apply
upstream.
"""

from __future__ import annotations

import cv2
import numpy as np


def _box_mean_var(
    img: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Local mean and variance with a single-pass box filter."""
    img32 = img.astype(np.float32)
    mean = cv2.boxFilter(img32, ddepth=-1, ksize=(window, window),
                          borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(img32 * img32, ddepth=-1, ksize=(window, window),
                             borderType=cv2.BORDER_REFLECT)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return mean, var


def detect_by_lab_darkness(
    image_bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
    window: int = 81,
    z_threshold: float = 1.5,
    min_abs_drop: float = 8.0,
) -> np.ndarray:
    """Local-darkness z-score detector on LAB L channel.

    Args:
        image_bgr: (H, W, 3) uint8 BGR image
        roi_mask:  (H, W) uint8 -- restrict to specimen surface
        window:    odd int, local neighbourhood size in px. Should be much
                   larger than typical crack width but smaller than specimen.
                   81 ~ 8 mm at 10 px/mm — good for paper3 cracks (3-8 px wide).
        z_threshold: pixel is "dark" if (local_mean - L) / local_std > z_threshold.
                     1.5 is moderate (~93rd percentile if Gaussian).
        min_abs_drop: also require absolute drop in L of at least this many
                      units. Prevents flagging pixels in already-dark regions.

    Returns:
        (H, W) uint8 in {0, 255}.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)

    win = window | 1  # ensure odd
    mean, var = _box_mean_var(L, win)
    std = np.sqrt(var + 1e-6)
    darkness = mean - L  # positive when pixel is dark relative to local mean
    z = darkness / (std + 1e-6)

    candidate = (z > z_threshold) & (darkness > min_abs_drop)
    mask = (candidate.astype(np.uint8)) * 255

    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)

    # Light morphology: drop isolated single pixels (noise)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    return mask


def detect_by_local_color_distance(
    image_bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
    window: int = 81,
    distance_threshold: float = 12.0,
) -> np.ndarray:
    """Mahalanobis-ish Δ in LAB ab plane.

    Cracks usually share the same hue as the rock but are darker. Some cracks
    however have a slightly different hue (mineral filling, oxidation). This
    detector flags pixels whose (a, b) deviates from the local mean by more
    than `distance_threshold`. Use it as a *complementary* signal.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    ab = lab[:, :, 1:3].astype(np.float32)  # (H, W, 2)

    win = window | 1
    mean_a, _ = _box_mean_var(ab[:, :, 0], win)
    mean_b, _ = _box_mean_var(ab[:, :, 1], win)
    da = ab[:, :, 0] - mean_a
    db = ab[:, :, 1] - mean_b
    distance = np.sqrt(da * da + db * db)

    mask = (distance > distance_threshold).astype(np.uint8) * 255
    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)
    return mask


def multi_scale_color_detect(
    image_bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
    windows: tuple[int, ...] = (41, 81, 161),
    z_threshold: float = 1.5,
    min_abs_drop: float = 8.0,
    vote_required: int = 2,
) -> np.ndarray:
    """Multi-scale L-darkness with majority voting.

    Different crack widths emerge at different window sizes. A pixel is kept
    only if it survives at least `vote_required` scales — strong noise
    suppression while preserving real cracks (which are dark at all scales).

    Args:
        windows: list of odd window sizes (px). Smaller = sensitive to fine
                 cracks, larger = robust against texture.
        vote_required: minimum number of windows where the pixel is flagged.

    Returns:
        (H, W) uint8 in {0, 255}.
    """
    H, W = image_bgr.shape[:2]
    votes = np.zeros((H, W), dtype=np.uint8)
    for w in windows:
        m = detect_by_lab_darkness(
            image_bgr, roi_mask=roi_mask,
            window=w, z_threshold=z_threshold,
            min_abs_drop=min_abs_drop,
        )
        votes += (m > 0).astype(np.uint8)
    out = (votes >= vote_required).astype(np.uint8) * 255
    if roi_mask is not None:
        out = cv2.bitwise_and(out, roi_mask)
    # Cleanup: drop isolated specks
    out = cv2.morphologyEx(
        out, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    return out


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    # synthetic dark "crack" vertical line
    img[:, 95:105] = 50
    mask = detect_by_lab_darkness(img, window=51, z_threshold=1.5, min_abs_drop=5)
    print(f"smoke: input shape {img.shape}, output fg pixels: {int(mask.sum() // 255)}")
    print(f"  expected near 200x10 = 2000, got {int(mask.sum() // 255)}")
