"""paper3 runner: monkey-patches paper2 fracture pipeline for sandstone specimens.

Why this exists:
  - paper2's `detect_interference_mask` hard-codes a yellow HSV range
    [H=8-40, S=40-255, V=70-255] tuned for bright yellow rubber bands on
    grey granite. Brown sandstone falls inside that range and the whole
    specimen gets flagged as interference.
  - paper2's `band_row_strength_ratio` default 0.12 is too generous: any row
    with 12% "yellow" pixels gets erased. With brown rock, every row qualifies.

What this script does:
  1. Loads c1_fracture_pipeline.
  2. Replaces `detect_interference_mask` with a sandstone-friendly version
     that requires much higher saturation (S >= 130) so only true bright
     rubber bands are matched.
  3. Calls specimen_pipeline.run_for_specimen with the requested ID.

Usage:
  python paper3_runner.py --specimen S27
  python paper3_runner.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import c1_fracture_pipeline as engine
import specimen_pipeline


def _trim_border_mask(shape, border_trim_ratio):
    return engine.trim_border_mask(shape, border_trim_ratio)


def _largest_component_mask(mask):
    return engine.largest_component_mask(mask)


def detect_interference_mask_paper3(image, roi_mask, view_name, view_config):
    """Sandstone-aware interference detection.

    Differences vs paper2:
      - HSV yellow range tightened: S >= 130 (was 40-60). Brown sandstone has
        S typically 40-110, so it is rejected. Bright rubber bands have S 180-255.
      - band_row_strength_ratio default raised to 0.35 (config still wins).
      - Bands must form long horizontal stripes, so we additionally require the
        connected component to have aspect ratio >= 6.0 (was 4.0).
      - Cap/base padding rows reduced to 4 (was 10) so we do not erase the
        specimen top/bottom inches above and below the bands.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    border_mask = engine.trim_border_mask(
        image.shape,
        float(view_config.get("border_trim_ratio", engine.BORDER_TRIM_RATIO)),
    )

    # PAPER5 TUNE: rock is greenish-grey/yellow-tinted, so tighten S threshold
    # further (S >= 180) and narrow hue (orange band only, not yellow rock).
    yellow_1 = cv2.inRange(hsv, np.array([8, 180, 130]), np.array([22, 255, 255]))
    yellow_2 = cv2.inRange(hsv, np.array([12, 200, 150]), np.array([28, 255, 255]))
    band_candidate = cv2.bitwise_or(yellow_1, yellow_2)
    band_candidate = cv2.bitwise_and(band_candidate, roi_mask)
    band_candidate = cv2.morphologyEx(
        band_candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)),
        iterations=2,
    )
    band_candidate = cv2.morphologyEx(
        band_candidate,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)),
        iterations=1,
    )

    # Row expansion: require a much stronger row to qualify as a band row.
    row_strength = (band_candidate > 0).sum(axis=1)
    band_row_ratio = float(view_config.get("band_row_strength_ratio", 0.35))
    row_mask = np.zeros_like(band_candidate)
    strong_rows = np.where(row_strength > image.shape[1] * band_row_ratio)[0]
    if len(strong_rows) > 0:
        expanded_rows = set()
        for row in strong_rows:
            expand_rows = int(view_config.get("band_expand_rows", 10))
            for offset in range(-expand_rows, expand_rows + 1):
                expanded = row + offset
                if 0 <= expanded < image.shape[0]:
                    expanded_rows.add(expanded)
        for row in expanded_rows:
            row_mask[row, :] = 255
    band_candidate = cv2.bitwise_or(band_candidate, cv2.bitwise_and(row_mask, roi_mask))

    # Cap / base padding: keep narrow.
    if len(strong_rows) > 0:
        top_row = int(np.min(strong_rows))
        bottom_row = int(np.max(strong_rows))
        cap_mask = np.zeros_like(band_candidate)
        cap_limit = min(image.shape[0], top_row + int(view_config.get("cap_padding_rows", 4)))
        base_limit = max(0, bottom_row - int(view_config.get("base_padding_rows", 4)))
        cap_mask[:cap_limit, :] = 255
        cap_mask[base_limit:, :] = 255
        band_candidate = cv2.bitwise_or(band_candidate, cv2.bitwise_and(cap_mask, roi_mask))

    border_candidate = cv2.bitwise_and(border_mask, roi_mask)
    combined = cv2.bitwise_or(band_candidate, border_candidate)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, 8)
    filtered = np.zeros_like(combined)
    max_area = int(
        round(
            image.shape[0]
            * image.shape[1]
            * float(
                view_config.get(
                    "max_interference_component_area_ratio",
                    engine.MAX_INTERFERENCE_COMPONENT_AREA_RATIO,
                )
            )
        )
    )
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < engine.MIN_COMPONENT_AREA:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        aspect_ratio = max(w, h) / max(1, min(w, h))
        touches_border = x == 0 or y == 0 or x + w >= image.shape[1] or y + h >= image.shape[0]
        # Tight: only keep long thin horizontal bands (aspect >= 6) and small border crumbs.
        # PAPER5 fix v2: legitimate rubber bands wrap horizontally across the
        # image -- they touch left+right borders, have w>>h, aspect>=4.
        # The pathological case (merged blob covering whole specimen) has
        # h>>w. So require touches_border AND horizontal shape.
        is_horizontal_band = touches_border and (w > h) and (aspect_ratio >= 4.0)
        is_small_oriented = area <= max_area and aspect_ratio >= 6.0 and w > h
        if is_horizontal_band or is_small_oriented:
            filtered[labels == idx] = 255

    manual_path = engine.MANUAL_MASK_DIR / f"{view_name}_manual_mask.png"
    if manual_path.exists():
        manual_mask = cv2.imread(str(manual_path), cv2.IMREAD_GRAYSCALE)
        if manual_mask is not None:
            _, manual_mask = cv2.threshold(manual_mask, 127, 255, cv2.THRESH_BINARY)
            filtered = cv2.bitwise_or(filtered, manual_mask)
    return filtered


# ----------------------------------------------------------------------------
# Sandstone-friendly ROI mask: use blue HSV inverse (paper3 has blue cloth
# background, same as paper2). Otsu thresholding fails on brown sandstone in
# warm lighting because part of the specimen is brighter than the background.
# ----------------------------------------------------------------------------

BLUE_HSV_LOW = np.array([90, 50, 50], dtype=np.uint8)
BLUE_HSV_HIGH = np.array([130, 255, 255], dtype=np.uint8)


def build_roi_mask_paper3(image: np.ndarray) -> np.ndarray:
    """Adaptive ROI mask for paper5.

    Strategy:
      1. Try blue-HSV inverse (paper3 default; works for blue cloth background)
      2. If blue area is too small (< 15% of image), background is not blue
         (e.g. H150_view_04 has grey desk). Fall back to Saturation-based
         segmentation: rock has S ~ 30-80, desk/wall has S < 20, sky-blue
         has S > 100. So `S > 25` keeps rock and rejects bright neutral
         backgrounds.
      3. Always select the largest single connected component near image
         center, then close holes and median-blur.
    """
    H, W = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, BLUE_HSV_LOW, BLUE_HSV_HIGH)
    blue_frac = float(blue.sum()) / (H * W * 255.0)

    if blue_frac >= 0.15:
        # Paper3 default path
        fg = cv2.bitwise_not(blue)
    else:
        # Paper5 fallback for non-blue backgrounds (grey desk, white wall):
        # Otsu on grayscale separates the dark central specimen from the
        # bright surrounding background. This works robustly because
        # paper5 rocks are uniformly darker than any photo-studio surface.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Smooth to remove crack-induced local dark pixels from Otsu's stats
        gray_blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        _, dark_mask = cv2.threshold(
            gray_blurred, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        # Also require minimal saturation to reject any near-neutral
        # bright-ish "shadow" regions that Otsu might catch.
        sat = hsv[:, :, 1]
        _, sat_mask = cv2.threshold(sat, 15, 255, cv2.THRESH_BINARY)
        fg = cv2.bitwise_and(dark_mask, sat_mask)

    # Close holes (specimen has dark cracks that could be picked up as bg)
    fg = cv2.morphologyEx(
        fg,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)),
        iterations=2,
    )
    # Open to drop isolated specks
    fg = cv2.morphologyEx(
        fg,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    roi = engine.largest_component_mask(fg)
    roi = cv2.medianBlur(roi, 5)
    return roi


# ----------------------------------------------------------------------------
# Sandstone-friendly fracture extraction: wrap the original extract function,
# then run a vertical-axis long morphological close so the broken Canny+blackhat
# fragments of the same axial fracture get joined into one component.
# Rationale: UCS failure of cylindrical rock specimens is dominated by axial
# splitting; cracks are mostly vertical lines. Closing along the vertical
# direction connects the dots without blurring across truly separate cracks.
# ----------------------------------------------------------------------------

VERTICAL_CLOSE_LEN = 25  # px; ~2.5 mm at 10 px/mm
HORIZONTAL_CLOSE_LEN = 7   # smaller horizontal close to bridge gaps in inclined cracks

# Guided Filter post-processing (Chen 2021): preserves edges, kills speckle
# noise from blackhat + canny + frangi outputs that wasn't a real crack.
GF_RADIUS = 6              # px
GF_EPS = 1e-3
GF_THRESHOLD = 127

try:
    from postproc.guided_filter import guided_filter as _gf_func
    _GF_AVAILABLE = True
except ImportError:
    _gf_func = None
    _GF_AVAILABLE = False

# Color-difference detector (paper3 user insight: cracks are clearly darker
# brown/black against the lighter brown sandstone in LAB L channel). When
# available, it becomes the PRIMARY detection source; blackhat/Canny/Frangi
# are only used to supplement gaps the color detector didn't catch.
try:
    from detectors.color_darkness import multi_scale_color_detect as _color_detect
    _COLOR_AVAILABLE = True
except ImportError:
    _color_detect = None
    _COLOR_AVAILABLE = False

# PAPER5: color detector disabled. Grey-green limestone/shale texture is
# inseparable from real cracks by LAB darkness alone; tuning either misses
# all cracks OR floods 80% of the rock as "anomalously dark". paper5 will
# rely on annotation + Hybrid-Segmentor fine-tune to learn the rock-vs-crack
# colour invariance. The rule-based path below (blackhat+Canny+Frangi)
# provides a conservative baseline that user can clearly inspect for
# annotation.
PAPER5_COLOR_ENABLED = False
COLOR_WINDOWS = (41, 81, 161)
COLOR_Z_THRESHOLD = 2.4
COLOR_MIN_DROP = 20.0
COLOR_VOTE_REQUIRED = 3
COLOR_MIN_BLOB_PX = 120
COLOR_DOMINANCE_DILATE_PX = 10

ORIGINAL_EXTRACT = engine.extract_fracture_masks
ORIGINAL_PROCESS_VIEW = engine.process_single_view


def process_single_view_paper3(source_name, view_name, image_path,
                                angle_start_deg, angle_end_deg, view_config):
    """Wrapper that stashes the BGR image on view_config so the patched
    extract_fracture_masks_paper3 can run colour-based detection."""
    view_config = dict(view_config)  # never mutate the caller's dict
    bgr = cv2.imread(str(image_path))
    if bgr is not None:
        view_config["_paper3_image_bgr"] = bgr
    return ORIGINAL_PROCESS_VIEW(
        source_name, view_name, image_path,
        angle_start_deg, angle_end_deg, view_config,
    )


def extract_fracture_masks_paper3(preprocessed, roi_mask, interference_mask, view_config):
    raw, cleaned_algo = ORIGINAL_EXTRACT(preprocessed, roi_mask, interference_mask, view_config)

    # --- NEW: color-difference detector as PRIMARY source -------------------
    image_bgr = view_config.get("_paper3_image_bgr")
    if PAPER5_COLOR_ENABLED and _COLOR_AVAILABLE and image_bgr is not None:
        # PAPER5 fix: normalize non-ROI pixels to rock-median BGR so the
        # local-mean window inside the LAB-darkness detector is not
        # contaminated by bright desk / blue cloth pixels. Without this,
        # rock pixels near the ROI boundary look "anomalously dark" vs
        # a local mean pulled high by background, causing wholesale
        # over-detection in views with mixed-brightness backgrounds.
        roi_bool = (roi_mask > 0)
        if roi_bool.any():
            median_bgr = np.median(image_bgr[roi_bool], axis=0).astype(np.uint8)
            img_norm = image_bgr.copy()
            img_norm[~roi_bool] = median_bgr
        else:
            img_norm = image_bgr

        color_mask = _color_detect(
            img_norm, roi_mask=roi_mask,
            windows=COLOR_WINDOWS,
            z_threshold=COLOR_Z_THRESHOLD,
            min_abs_drop=COLOR_MIN_DROP,
            vote_required=COLOR_VOTE_REQUIRED,
        )
        # also drop interference area
        color_mask = cv2.bitwise_and(color_mask, cv2.bitwise_not(interference_mask))

        # paper5: drop small isolated blobs (texture speckle, not real cracks)
        if COLOR_MIN_BLOB_PX > 0:
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(color_mask, 8)
            keep = np.zeros_like(color_mask)
            for idx in range(1, n_lbl):
                if int(stats[idx, cv2.CC_STAT_AREA]) >= COLOR_MIN_BLOB_PX:
                    keep[lbls == idx] = 255
            color_mask = keep

        # Strategy: color dominates. Algo is allowed to contribute only in
        # pixels where the dilated color mask does NOT already cover -- this
        # prevents algo's high-precision-but-noisy output from polluting
        # color's clean output, while still letting algo fill cracks that
        # color missed (e.g. very thin or low-contrast ones).
        k = COLOR_DOMINANCE_DILATE_PX
        color_dilated = cv2.dilate(
            color_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)),
        )
        algo_supplement = cv2.bitwise_and(cleaned_algo, cv2.bitwise_not(color_dilated))
        cleaned = cv2.bitwise_or(color_mask, algo_supplement)
    else:
        cleaned = cleaned_algo

    # Vertical long close: connect axial fracture fragments
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, VERTICAL_CLOSE_LEN))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, v_kernel, iterations=1)

    # Horizontal short close: bridge gaps in inclined cracks
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (HORIZONTAL_CLOSE_LEN, 3))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, h_kernel, iterations=1)

    # Re-apply ROI + interference mask so close-induced bleed doesn't escape
    cleaned = cv2.bitwise_and(cleaned, roi_mask)
    cleaned = cv2.bitwise_and(cleaned, cv2.bitwise_not(interference_mask))

    # Drop tiny isolated pixels created by the close pass
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )

    # Guided Filter post-processing (Chen 2021): use the bilateral-denoised
    # `preprocessed` image as guide. Edge-preserving smoothing kills speckle
    # noise from blackhat+canny+frangi while keeping thin crack edges sharp.
    # Re-binarise at GF_THRESHOLD afterwards. Skipped if postproc module
    # isn't importable (e.g. running outside fracture_pipeline/).
    if _GF_AVAILABLE and _gf_func is not None:
        gf_out = _gf_func(preprocessed, cleaned, radius=GF_RADIUS, eps=GF_EPS)
        cleaned = (gf_out >= GF_THRESHOLD).astype(np.uint8) * 255
        # Re-apply ROI + interference (GF can leak slightly across edges)
        cleaned = cv2.bitwise_and(cleaned, roi_mask)
        cleaned = cv2.bitwise_and(cleaned, cv2.bitwise_not(interference_mask))

    return raw, cleaned


# Apply monkey-patches.
engine.detect_interference_mask = detect_interference_mask_paper3
engine.build_roi_mask = build_roi_mask_paper3
engine.extract_fracture_masks = extract_fracture_masks_paper3
engine.process_single_view = process_single_view_paper3  # stash BGR for color detector


ALL_SPECIMENS = ["S27", "S28", "S36", "S39"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run paper2 fracture pipeline on paper3 sandstone specimens (with sandstone-aware interference detection).")
    p.add_argument("--specimen", default=None, help="Specimen ID, e.g. S27")
    p.add_argument("--all", action="store_true", help="Run all paper3 specimens")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.all:
        ids = ALL_SPECIMENS
    elif args.specimen:
        ids = [args.specimen]
    else:
        ids = ["S27"]

    for sid in ids:
        print(f"\n{'=' * 70}\nRunning paper3 specimen {sid}\n{'=' * 70}")
        specimen_pipeline.run_for_specimen(sid)


if __name__ == "__main__":
    main()
