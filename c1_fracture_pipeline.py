"""
C1 fracture extraction and cylindrical side-surface reconstruction pipeline.

This script implements a self-contained engineering workflow for:
1. Standardizing four side-view images for specimen C1.
2. Suppressing interference such as elastic bands, residual crop borders,
   and background leakage.
3. Extracting fracture masks and skeletons.
4. Mapping all views onto an unwrapped cylindrical surface.
5. Rendering a 3D cylindrical surface crack visualization.
6. Exporting metrics, manifests, and a Markdown report.

The implementation intentionally favors transparency and debuggability over
black-box accuracy. Intermediate outputs are saved for inspection.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

try:
    from skimage.filters import frangi as _skimage_frangi
    _SKIMAGE_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _skimage_frangi = None
    _SKIMAGE_AVAILABLE = False


SPECIMEN_ID = "C1"
ROOT_DIR = Path(__file__).resolve().parent
INPUT_DIR = ROOT_DIR / "breakfigure" / SPECIMEN_ID
OUTPUT_ROOT = ROOT_DIR / "c1_analysis"
MANUAL_MASK_DIR = OUTPUT_ROOT / "manual_interference_masks"
MANUAL_CRACK_PRIOR_DIR = OUTPUT_ROOT / "manual_crack_priors"
VIEW_CONFIG_PATH = ROOT_DIR / "c1_view_config.json"

ORIGINAL_VIEWS_DIR = OUTPUT_ROOT / "original_views"
RENAMED_VIEWS_DIR = OUTPUT_ROOT / "renamed_views"
ROI_MASKS_DIR = OUTPUT_ROOT / "roi_masks"
INTERFERENCE_MASKS_DIR = OUTPUT_ROOT / "interference_masks"
PREPROCESSED_DIR = OUTPUT_ROOT / "preprocessed"
RAW_MASKS_DIR = OUTPUT_ROOT / "fracture_masks_raw"
CLEAN_MASKS_DIR = OUTPUT_ROOT / "fracture_masks_clean"
SKELETONS_DIR = OUTPUT_ROOT / "fracture_skeletons"
OVERLAYS_DIR = OUTPUT_ROOT / "overlays"
UNWRAP_DIR = OUTPUT_ROOT / "unwrap"
RECONSTRUCTION_DIR = OUTPUT_ROOT / "reconstruction_3d"
METRICS_DIR = OUTPUT_ROOT / "metrics"
LOGS_DIR = OUTPUT_ROOT / "logs"
DL_MASK_DIR = OUTPUT_ROOT / "dl_masks"

MANIFEST_PATH = OUTPUT_ROOT / "manifest.csv"
MANUAL_EDITS_PATH = LOGS_DIR / "manual_edits.md"
VIEW_METRICS_PATH = METRICS_DIR / "fracture_metrics_per_view.csv"
SPECIMEN_METRICS_PATH = METRICS_DIR / "fracture_metrics_per_specimen.csv"
POINT_CLOUD_PATH = RECONSTRUCTION_DIR / "C1_surface_points.csv"
REPORT_PATH = OUTPUT_ROOT / "C1_processing_report.md"

IMAGE_ORDER = ["11.jpg", "12.jpg", "13.jpg", "14.jpg"]
VIEW_NAMES = ["C1_view_01", "C1_view_02", "C1_view_03", "C1_view_04"]
VIEW_ANGLE_RANGES = [(0, 90), (90, 180), (180, 270), (270, 360)]

SPECIMEN_HEIGHT_MM = 100.0
SPECIMEN_DIAMETER_MM = 50.0
SPECIMEN_RADIUS_MM = SPECIMEN_DIAMETER_MM / 2.0
SPECIMEN_CIRCUMFERENCE_MM = math.pi * SPECIMEN_DIAMETER_MM
UNWRAP_PIXELS_PER_MM = 10
UNWRAP_WIDTH = int(round(SPECIMEN_CIRCUMFERENCE_MM * UNWRAP_PIXELS_PER_MM))
UNWRAP_HEIGHT = int(round(SPECIMEN_HEIGHT_MM * UNWRAP_PIXELS_PER_MM))

BORDER_TRIM_RATIO = 0.03
MIN_COMPONENT_AREA = 18
MAX_INTERFERENCE_COMPONENT_AREA_RATIO = 0.08
MIN_SKELETON_COMPONENT_PIXELS = 12
MIN_COMPONENT_ASPECT_RATIO = 1.8


@dataclass
class ViewOutputs:
    view_name: str
    source_name: str
    angle_start_deg: int
    angle_end_deg: int
    image_path: Path
    roi_mask_path: Path
    interference_mask_path: Path
    preprocessed_path: Path
    raw_mask_path: Path
    clean_mask_path: Path
    skeleton_path: Path
    overlay_path: Path
    width: int
    height: int
    roi_area_pixels: int
    fracture_area_pixels: int
    skeleton_pixels: int
    connected_components: int
    branch_points: int
    dominant_orientation_deg: float
    total_trace_length_px: float
    fracture_area_ratio: float


def ensure_output_dirs() -> None:
    for path in [
        OUTPUT_ROOT,
        ORIGINAL_VIEWS_DIR,
        RENAMED_VIEWS_DIR,
        ROI_MASKS_DIR,
        INTERFERENCE_MASKS_DIR,
        PREPROCESSED_DIR,
        RAW_MASKS_DIR,
        CLEAN_MASKS_DIR,
        SKELETONS_DIR,
        OVERLAYS_DIR,
        UNWRAP_DIR,
        RECONSTRUCTION_DIR,
        METRICS_DIR,
        LOGS_DIR,
        MANUAL_MASK_DIR,
        MANUAL_CRACK_PRIOR_DIR,
        DL_MASK_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    if not MANUAL_EDITS_PATH.exists():
        MANUAL_EDITS_PATH.write_text(
            "# Manual interference mask edits\n\n"
            "Add notes here if manual masks are created or revised.\n",
            encoding="utf-8",
        )


def log(message: str) -> None:
    print(message, flush=True)


def load_view_config() -> dict[str, dict[str, object]]:
    if not VIEW_CONFIG_PATH.exists():
        return {}
    payload = json.loads(VIEW_CONFIG_PATH.read_text(encoding="utf-8"))
    defaults = payload.get("defaults", {})
    merged: dict[str, dict[str, object]] = {}
    for view_name in VIEW_NAMES:
        merged[view_name] = {**defaults, **payload.get("views", {}).get(view_name, {})}
    return merged


def load_required_images() -> list[tuple[str, str, Path]]:
    missing = [name for name in IMAGE_ORDER if not (INPUT_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected C1 images: {missing}")
    items: list[tuple[str, str, Path]] = []
    for source_name, view_name, angle_range in zip(
        IMAGE_ORDER,
        VIEW_NAMES,
        VIEW_ANGLE_RANGES,
    ):
        source_path = INPUT_DIR / source_name
        copied_path = ORIGINAL_VIEWS_DIR / source_name
        renamed_path = RENAMED_VIEWS_DIR / f"{view_name}.jpg"
        image = cv2.imread(str(source_path))
        if image is None:
            raise RuntimeError(f"Failed to read input image: {source_path}")
        cv2.imwrite(str(copied_path), image)
        cv2.imwrite(str(renamed_path), image)
        items.append((source_name, view_name, renamed_path))
    return items


def write_manifest(entries: Iterable[dict[str, object]]) -> None:
    fieldnames = [
        "specimen_id",
        "source_name",
        "view_name",
        "renamed_file",
        "angle_start_deg",
        "angle_end_deg",
        "status",
    ]
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            writer.writerow(entry)


def largest_component_mask(binary_mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, 8)
    if num_labels <= 1:
        return binary_mask.copy()
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest_idx, 255, 0).astype(np.uint8)


def build_roi_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if np.mean(gray[thresh > 0]) > np.mean(gray[thresh == 0]):
        binary = thresh
    else:
        binary = cv2.bitwise_not(thresh)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    roi = largest_component_mask(opened)
    roi = cv2.medianBlur(roi, 5)
    return roi


def trim_border_mask(shape: tuple[int, int], border_trim_ratio: float) -> np.ndarray:
    height, width = shape[:2]
    trim_x = max(2, int(round(width * border_trim_ratio)))
    trim_y = max(2, int(round(height * border_trim_ratio)))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[:trim_y, :] = 255
    mask[-trim_y:, :] = 255
    mask[:, :trim_x] = 255
    mask[:, -trim_x:] = 255
    return mask


def components_touching_border(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    if num_labels <= 1:
        return out
    height, width = mask.shape
    for idx in range(1, num_labels):
        x = stats[idx, cv2.CC_STAT_LEFT]
        y = stats[idx, cv2.CC_STAT_TOP]
        w = stats[idx, cv2.CC_STAT_WIDTH]
        h = stats[idx, cv2.CC_STAT_HEIGHT]
        touches = x <= 0 or y <= 0 or (x + w) >= width or (y + h) >= height
        if touches:
            out[labels == idx] = 255
    return out


def detect_interference_mask(
    image: np.ndarray,
    roi_mask: np.ndarray,
    view_name: str,
    view_config: dict[str, object],
) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    border_mask = trim_border_mask(
        image.shape,
        float(view_config.get("border_trim_ratio", BORDER_TRIM_RATIO)),
    )

    # Target the rubber bands directly using yellow/orange color ranges.
    yellow_1 = cv2.inRange(hsv, np.array([8, 60, 70]), np.array([28, 255, 255]))
    yellow_2 = cv2.inRange(hsv, np.array([18, 40, 90]), np.array([40, 255, 255]))
    band_candidate = cv2.bitwise_or(yellow_1, yellow_2)
    band_candidate = cv2.bitwise_and(band_candidate, roi_mask)
    band_candidate = cv2.morphologyEx(
        band_candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)),
        iterations=2,
    )
    band_candidate = cv2.morphologyEx(
        band_candidate,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)),
        iterations=1,
    )

    # Expand to full horizontal rows where the rubber band is clearly present.
    row_strength = (band_candidate > 0).sum(axis=1)
    row_mask = np.zeros_like(band_candidate)
    strong_rows = np.where(
        row_strength > image.shape[1] * float(view_config.get("band_row_strength_ratio", 0.12))
    )[0]
    if len(strong_rows) > 0:
        expanded_rows = set()
        for row in strong_rows:
            expand_rows = int(view_config.get("band_expand_rows", 16))
            for offset in range(-expand_rows, expand_rows + 1):
                expanded = row + offset
                if 0 <= expanded < image.shape[0]:
                    expanded_rows.add(expanded)
        for row in expanded_rows:
            row_mask[row, :] = 255
    band_candidate = cv2.bitwise_or(band_candidate, cv2.bitwise_and(row_mask, roi_mask))

    # Suppress the cap region above the top band and the base region below the bottom band.
    if len(strong_rows) > 0:
        top_row = int(np.min(strong_rows))
        bottom_row = int(np.max(strong_rows))
        cap_mask = np.zeros_like(band_candidate)
        cap_limit = min(image.shape[0], top_row + int(view_config.get("cap_padding_rows", 6)))
        base_limit = max(0, bottom_row - int(view_config.get("base_padding_rows", 6)))
        cap_mask[:cap_limit, :] = 255
        cap_mask[base_limit:, :] = 255
        band_candidate = cv2.bitwise_or(band_candidate, cv2.bitwise_and(cap_mask, roi_mask))

    # Crop remnants are limited to the outer border only.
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
                    MAX_INTERFERENCE_COMPONENT_AREA_RATIO,
                )
            )
        )
    )
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < MIN_COMPONENT_AREA:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        aspect_ratio = max(w, h) / max(1, min(w, h))
        touches_border = x == 0 or y == 0 or x + w >= image.shape[1] or y + h >= image.shape[0]
        if touches_border or (area <= max_area and aspect_ratio >= 4.0):
            filtered[labels == idx] = 255

    manual_path = MANUAL_MASK_DIR / f"{view_name}_manual_mask.png"
    if manual_path.exists():
        manual_mask = cv2.imread(str(manual_path), cv2.IMREAD_GRAYSCALE)
        if manual_mask is not None:
            _, manual_mask = cv2.threshold(manual_mask, 127, 255, cv2.THRESH_BINARY)
            filtered = cv2.bitwise_or(filtered, manual_mask)
    return filtered


def preprocess_for_fractures(
    image: np.ndarray,
    roi_mask: np.ndarray,
    interference_mask: np.ndarray,
    view_config: dict[str, object],
) -> np.ndarray:
    masked = image.copy()
    suppress_mask = cv2.bitwise_or(cv2.bitwise_not(roi_mask), interference_mask)
    masked[suppress_mask > 0] = (255, 255, 255)
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=float(view_config.get("clahe_clip_limit", 2.2)),
        tileGridSize=(8, 8),
    )
    enhanced = clahe.apply(gray)
    if enhanced.mean() > 140:
        log_enhanced = (np.log1p(enhanced.astype(np.float32)) / np.log(256.0) * 255.0)
        enhanced = log_enhanced.astype(np.uint8)
    denoised = cv2.bilateralFilter(
        enhanced,
        int(view_config.get("bilateral_d", 7)),
        float(view_config.get("bilateral_sigma_color", 60)),
        float(view_config.get("bilateral_sigma_space", 60)),
    )
    return denoised


def filter_fracture_components(
    mask: np.ndarray,
    interference_mask: np.ndarray,
    signal_image: np.ndarray,
    view_config: dict[str, object],
) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    cleaned = np.zeros_like(mask)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < int(view_config.get("min_component_area", MIN_COMPONENT_AREA)):
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        component = (labels == idx).astype(np.uint8) * 255
        overlap = cv2.countNonZero(cv2.bitwise_and(component, interference_mask))
        if overlap > float(view_config.get("interference_overlap_ratio", 0.3)) * area:
            continue
        aspect_ratio = max(w, h) / max(1, min(w, h))
        fill_ratio = area / max(1, w * h)
        mean_signal = float(signal_image[labels == idx].mean()) if area > 0 else 0.0
        if aspect_ratio < float(
            view_config.get("min_component_aspect_ratio", MIN_COMPONENT_ASPECT_RATIO)
        ):
            continue
        if fill_ratio > float(view_config.get("component_fill_ratio_limit", 0.65)) and aspect_ratio < float(
            view_config.get("component_fill_ratio_aspect_gate", 2.6)
        ):
            continue
        if mean_signal < float(view_config.get("component_mean_signal_threshold", 18.0)) and aspect_ratio < float(
            view_config.get("component_mean_signal_aspect_gate", 3.2)
        ):
            continue
        cleaned[labels == idx] = 255
    return cleaned


def extract_fracture_masks(
    preprocessed: np.ndarray,
    roi_mask: np.ndarray,
    interference_mask: np.ndarray,
    view_config: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    masked = cv2.bitwise_and(preprocessed, preprocessed, mask=roi_mask)
    masked = cv2.bitwise_and(masked, cv2.bitwise_not(interference_mask))

    blackhat = cv2.morphologyEx(
        masked,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (
                int(view_config.get("blackhat_kernel", 11)),
                int(view_config.get("blackhat_kernel", 11)),
            ),
        ),
    )
    blackhat = cv2.GaussianBlur(blackhat, (3, 3), 0)
    otsu_threshold, dark_cracks = cv2.threshold(
        blackhat,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    positive_region = blackhat[roi_mask > 0]
    if positive_region.size > 0:
        percentile_threshold = float(
            np.percentile(
                positive_region,
                float(view_config.get("blackhat_percentile", 92)),
            )
        )
        strong_threshold = max(
            float(view_config.get("blackhat_floor_threshold", 0)),
            float(otsu_threshold),
            percentile_threshold,
        )
        _, dark_cracks = cv2.threshold(
            blackhat,
            strong_threshold,
            255,
            cv2.THRESH_BINARY,
        )

    # DL seed integration: if a deep-learning mask exists for this view AND it is enabled
    # in the per-view config, merge it into the dark_cracks signal so that downstream
    # component filtering and morphology cleanup apply uniformly. The mask is expected to
    # have come from cracksam_infer.py (Stage D3) at:
    #     {OUTPUT_ROOT}/dl_masks/{view_name}_dl_mask.png
    # The probability map at {view}_dl_prob.png is also consulted if configured.
    if bool(view_config.get("use_dl_seed", False)):
        view_name = str(view_config.get("_view_name", ""))
        if view_name:
            dl_mask_path = DL_MASK_DIR / f"{view_name}_dl_mask.png"
            if dl_mask_path.exists():
                dl_mask = cv2.imread(str(dl_mask_path), cv2.IMREAD_GRAYSCALE)
                if dl_mask is not None and dl_mask.shape == masked.shape:
                    _, dl_mask = cv2.threshold(dl_mask, 127, 255, cv2.THRESH_BINARY)
                    # Optionally erode the DL mask slightly to suppress false-positive halos
                    erode_px = int(view_config.get("dl_seed_erode_px", 0))
                    if erode_px > 0:
                        dl_mask = cv2.erode(
                            dl_mask,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (erode_px, erode_px)),
                        )
                    # Honour ROI + interference like the rest of the pipeline
                    dl_mask = cv2.bitwise_and(dl_mask, roi_mask)
                    dl_mask = cv2.bitwise_and(dl_mask, cv2.bitwise_not(interference_mask))
                    dark_cracks = cv2.bitwise_or(dark_cracks, dl_mask)

    if bool(view_config.get("use_frangi", False)) and _SKIMAGE_AVAILABLE:
        sigma_max = int(view_config.get("frangi_sigma_max", 3))
        sigma_max = max(1, sigma_max)
        sigmas = tuple(range(1, sigma_max + 1))
        frangi_input = masked.astype(np.float32) / 255.0
        frangi_resp = _skimage_frangi(
            frangi_input,
            sigmas=sigmas,
            black_ridges=True,
        )
        # frangi response is in [0, ~1]; normalize to uint8 by max so weak responses survive
        finite = np.isfinite(frangi_resp)
        if finite.any():
            scale = float(frangi_resp[finite].max())
            if scale > 1e-6:
                frangi_resp = np.clip(frangi_resp / scale, 0.0, 1.0)
        frangi_u8 = (frangi_resp * 255.0).astype(np.uint8)
        frangi_u8 = cv2.bitwise_and(frangi_u8, frangi_u8, mask=roi_mask)
        roi_vals = frangi_u8[roi_mask > 0]
        if roi_vals.size > 0:
            frangi_pct = float(
                view_config.get("frangi_percentile", 96.0)
            )
            frangi_floor = float(view_config.get("frangi_floor_threshold", 20.0))
            frangi_thr = max(frangi_floor, float(np.percentile(roi_vals, frangi_pct)))
            _, frangi_mask = cv2.threshold(frangi_u8, frangi_thr, 255, cv2.THRESH_BINARY)
            dark_cracks = cv2.bitwise_or(dark_cracks, frangi_mask)

    edges = cv2.Canny(
        masked,
        int(view_config.get("canny_low", 35)),
        int(view_config.get("canny_high", 95)),
    )
    raw = cv2.bitwise_or(dark_cracks, edges)
    raw = cv2.bitwise_and(raw, roi_mask)
    raw = cv2.bitwise_and(raw, cv2.bitwise_not(interference_mask))
    raw = cv2.morphologyEx(
        raw,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=2,
    )
    raw = cv2.morphologyEx(
        raw,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    cleaned = filter_fracture_components(raw, interference_mask, blackhat, view_config)
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_ERODE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    return raw, cleaned


def skeletonize(binary_mask: np.ndarray) -> np.ndarray:
    binary = (binary_mask > 0).astype(np.uint8) * 255
    skeleton = np.zeros_like(binary)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp = np.zeros_like(binary)
    eroded = np.zeros_like(binary)
    while True:
        eroded = cv2.erode(binary, element)
        opened = cv2.dilate(eroded, element)
        temp = cv2.subtract(binary, opened)
        skeleton = cv2.bitwise_or(skeleton, temp)
        binary = eroded.copy()
        if cv2.countNonZero(binary) == 0:
            break
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton, 8)
    filtered = np.zeros_like(skeleton)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area >= MIN_SKELETON_COMPONENT_PIXELS:
            filtered[labels == idx] = 255
    return filtered


def compute_branch_points(skeleton: np.ndarray) -> int:
    binary = (skeleton > 0).astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    counts = cv2.filter2D(binary, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    # pixel value 10 means center pixel present; subtract 10 to get neighbors.
    neighbors = counts - 10
    branch_map = np.logical_and(binary == 1, neighbors >= 3)
    return int(np.count_nonzero(branch_map))


def compute_connected_components(mask: np.ndarray) -> int:
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask, 8)
    return max(0, num_labels - 1)


def component_orientations(mask: np.ndarray) -> tuple[float, np.ndarray]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    angles: list[float] = []
    weights: list[float] = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < MIN_SKELETON_COMPONENT_PIXELS:
            continue
        coords = np.column_stack(np.where(labels == idx))
        if len(coords) < 2:
            continue
        y = coords[:, 0].astype(np.float32)
        x = coords[:, 1].astype(np.float32)
        vx, vy, _, _ = cv2.fitLine(
            np.column_stack((x, y)).astype(np.float32),
            cv2.DIST_L2,
            0,
            0.01,
            0.01,
        )
        vx_scalar = float(vx.ravel()[0])
        vy_scalar = float(vy.ravel()[0])
        angle = (math.degrees(math.atan2(vy_scalar, vx_scalar)) + 180.0) % 180.0
        angles.append(angle)
        weights.append(float(area))
    if not angles:
        return 0.0, np.zeros(18, dtype=np.float64)
    angles_arr = np.array(angles, dtype=np.float64)
    weights_arr = np.array(weights, dtype=np.float64)
    hist, _ = np.histogram(angles_arr, bins=18, range=(0, 180), weights=weights_arr)
    dominant_bin = int(np.argmax(hist))
    dominant_angle = dominant_bin * 10.0 + 5.0
    return dominant_angle, hist


def create_overlay(image: np.ndarray, clean_mask: np.ndarray, interference_mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    overlay[interference_mask > 0] = (0, 165, 255)  # orange
    overlay[clean_mask > 0] = (0, 0, 255)  # red
    return cv2.addWeighted(image, 0.55, overlay, 0.45, 0)


def save_grayscale(path: Path, image: np.ndarray) -> None:
    cv2.imwrite(str(path), image)


def load_manual_crack_prior(view_name: str, shape: tuple[int, int]) -> np.ndarray:
    prior_path = MANUAL_CRACK_PRIOR_DIR / f"{view_name}_crack_prior.png"
    if not prior_path.exists():
        return np.zeros(shape, dtype=np.uint8)
    prior = cv2.imread(str(prior_path), cv2.IMREAD_GRAYSCALE)
    if prior is None:
        return np.zeros(shape, dtype=np.uint8)
    if prior.shape != shape:
        prior = cv2.resize(prior, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    _, prior = cv2.threshold(prior, 127, 255, cv2.THRESH_BINARY)
    return prior


def process_single_view(
    source_name: str,
    view_name: str,
    image_path: Path,
    angle_start_deg: int,
    angle_end_deg: int,
    view_config: dict[str, object],
) -> ViewOutputs:
    log(f"Processing {view_name} from {source_name}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read {image_path}")
    height, width = image.shape[:2]

    roi_mask = build_roi_mask(image)
    interference_mask = detect_interference_mask(image, roi_mask, view_name, view_config)
    preprocessed = preprocess_for_fractures(image, roi_mask, interference_mask, view_config)
    # Pass view_name through view_config so that view-specific consumers (e.g. DL seed loader)
    # can locate per-view auxiliary files. Local copy avoids mutating the caller's dict.
    extract_cfg = dict(view_config)
    extract_cfg["_view_name"] = view_name
    raw_mask, clean_mask = extract_fracture_masks(preprocessed, roi_mask, interference_mask, extract_cfg)
    # Save the algorithm-only clean mask (BEFORE any manual prior OR'ing) so honest
    # evaluation can compute IoU vs prior without circularity.
    clean_algorithm_only = clean_mask.copy()
    crack_prior = load_manual_crack_prior(view_name, clean_mask.shape)
    if cv2.countNonZero(crack_prior) > 0:
        # Dilate ROI by a brush-stroke buffer so that hand-drawn strokes which slightly
        # overshoot the specimen silhouette are preserved. Without this buffer ~60% of the
        # user's annotation is killed by the strict bitwise_and(ROI).
        prior_buffer_px = int(view_config.get("crack_prior_roi_buffer_px", 12))
        if prior_buffer_px > 0:
            buffer_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * prior_buffer_px + 1, 2 * prior_buffer_px + 1),
            )
            roi_for_prior = cv2.dilate(roi_mask, buffer_kernel, iterations=1)
        else:
            roi_for_prior = roi_mask
        crack_prior = cv2.bitwise_and(crack_prior, roi_for_prior)
        # Intentionally do NOT bitwise_and with interference_mask: the user's hand-drawn
        # prior is a higher-authority annotation than the auto interference detector. If
        # the user marked something as a crack, we trust them. Auto interference filtering
        # is still applied to the rest of the (automatically detected) clean_mask above.
        clean_mask = cv2.bitwise_or(clean_mask, crack_prior)
        clean_mask = cv2.morphologyEx(
            clean_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
    skeleton = skeletonize(clean_mask)
    overlay = create_overlay(image, clean_mask, interference_mask)

    roi_mask_path = ROI_MASKS_DIR / f"{view_name}_roi_mask.png"
    interference_mask_path = INTERFERENCE_MASKS_DIR / f"{view_name}_interference_mask.png"
    preprocessed_path = PREPROCESSED_DIR / f"{view_name}_preprocessed.png"
    raw_mask_path = RAW_MASKS_DIR / f"{view_name}_raw_mask.png"
    clean_mask_path = CLEAN_MASKS_DIR / f"{view_name}_clean_mask.png"
    skeleton_path = SKELETONS_DIR / f"{view_name}_skeleton.png"
    overlay_path = OVERLAYS_DIR / f"{view_name}_overlay.png"

    save_grayscale(roi_mask_path, roi_mask)
    save_grayscale(interference_mask_path, interference_mask)
    save_grayscale(preprocessed_path, preprocessed)
    save_grayscale(raw_mask_path, raw_mask)
    save_grayscale(clean_mask_path, clean_mask)
    # Sibling file: algorithm-only mask (no prior injection) for honest evaluation.
    algo_only_dir = CLEAN_MASKS_DIR.parent / "fracture_masks_clean_nopprior"
    algo_only_dir.mkdir(parents=True, exist_ok=True)
    save_grayscale(algo_only_dir / f"{view_name}_clean_nopprior.png", clean_algorithm_only)
    save_grayscale(skeleton_path, skeleton)
    cv2.imwrite(str(overlay_path), overlay)

    roi_area_pixels = int(cv2.countNonZero(roi_mask))
    fracture_area_pixels = int(cv2.countNonZero(clean_mask))
    skeleton_pixels = int(cv2.countNonZero(skeleton))
    connected_components = compute_connected_components(clean_mask)
    branch_points = compute_branch_points(skeleton)
    dominant_orientation_deg, _ = component_orientations(skeleton)
    total_trace_length_px = float(skeleton_pixels)
    fracture_area_ratio = fracture_area_pixels / max(1, roi_area_pixels)

    return ViewOutputs(
        view_name=view_name,
        source_name=source_name,
        angle_start_deg=angle_start_deg,
        angle_end_deg=angle_end_deg,
        image_path=image_path,
        roi_mask_path=roi_mask_path,
        interference_mask_path=interference_mask_path,
        preprocessed_path=preprocessed_path,
        raw_mask_path=raw_mask_path,
        clean_mask_path=clean_mask_path,
        skeleton_path=skeleton_path,
        overlay_path=overlay_path,
        width=width,
        height=height,
        roi_area_pixels=roi_area_pixels,
        fracture_area_pixels=fracture_area_pixels,
        skeleton_pixels=skeleton_pixels,
        connected_components=connected_components,
        branch_points=branch_points,
        dominant_orientation_deg=dominant_orientation_deg,
        total_trace_length_px=total_trace_length_px,
        fracture_area_ratio=fracture_area_ratio,
    )


def resize_binary(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return np.where(resized > 0, 255, 0).astype(np.uint8)


def unwrap_views(view_outputs: list[ViewOutputs]) -> tuple[np.ndarray, np.ndarray]:
    unwrap_mask = np.zeros((UNWRAP_HEIGHT, UNWRAP_WIDTH), dtype=np.uint8)
    unwrap_skeleton = np.zeros((UNWRAP_HEIGHT, UNWRAP_WIDTH), dtype=np.uint8)
    sector_widths = []
    start_px = 0
    for index, output in enumerate(view_outputs):
        end_px = int(round((index + 1) * UNWRAP_WIDTH / len(view_outputs)))
        sector_width = end_px - start_px
        sector_widths.append(sector_width)
        clean_mask = cv2.imread(str(output.clean_mask_path), cv2.IMREAD_GRAYSCALE)
        skeleton = cv2.imread(str(output.skeleton_path), cv2.IMREAD_GRAYSCALE)
        if clean_mask is None or skeleton is None:
            raise RuntimeError(f"Failed to reload masks for {output.view_name}")
        resized_mask = resize_binary(clean_mask, (sector_width, UNWRAP_HEIGHT))
        resized_skeleton = resize_binary(skeleton, (sector_width, UNWRAP_HEIGHT))
        existing = unwrap_skeleton[:, start_px:end_px]
        merged_skeleton = np.where(
            np.logical_and(existing > 0, resized_skeleton > 0),
            np.minimum(existing, resized_skeleton),
            np.maximum(existing, resized_skeleton),
        ).astype(np.uint8)
        unwrap_mask[:, start_px:end_px] = np.maximum(
            unwrap_mask[:, start_px:end_px],
            resized_mask,
        )
        unwrap_skeleton[:, start_px:end_px] = merged_skeleton
        start_px = end_px
    cv2.imwrite(str(UNWRAP_DIR / "C1_unwrap_mask.png"), unwrap_mask)
    cv2.imwrite(str(UNWRAP_DIR / "C1_unwrap_skeleton.png"), unwrap_skeleton)
    return unwrap_mask, unwrap_skeleton


def count_boundary_crossings(unwrap_skeleton: np.ndarray) -> int:
    sector_edges = [
        int(round(UNWRAP_WIDTH / 4)),
        int(round(UNWRAP_WIDTH / 2)),
        int(round(3 * UNWRAP_WIDTH / 4)),
    ]
    crossings = 0
    for edge in sector_edges:
        left = unwrap_skeleton[:, max(0, edge - 2):edge]
        right = unwrap_skeleton[:, edge:min(UNWRAP_WIDTH, edge + 2)]
        if cv2.countNonZero(left) > 0 and cv2.countNonZero(right) > 0:
            crossings += 1
    return crossings


def render_3d_surface(unwrap_skeleton: np.ndarray) -> None:
    ys, xs = np.where(unwrap_skeleton > 0)
    if len(xs) == 0:
        POINT_CLOUD_PATH.write_text("x_mm,y_mm,z_mm\n", encoding="utf-8")
        plt.figure(figsize=(8, 8))
        plt.text(0.5, 0.5, "No fracture points detected", ha="center", va="center")
        plt.axis("off")
        plt.savefig(RECONSTRUCTION_DIR / "C1_cylinder_3d.png", dpi=200, bbox_inches="tight")
        plt.close()
        return

    s_mm = xs / UNWRAP_PIXELS_PER_MM
    z_mm = SPECIMEN_HEIGHT_MM - (ys / UNWRAP_PIXELS_PER_MM)
    theta = 2.0 * math.pi * s_mm / SPECIMEN_CIRCUMFERENCE_MM
    x_mm = SPECIMEN_RADIUS_MM * np.cos(theta)
    y_mm = SPECIMEN_RADIUS_MM * np.sin(theta)

    df = pd.DataFrame({"x_mm": x_mm, "y_mm": y_mm, "z_mm": z_mm})
    df.to_csv(POINT_CLOUD_PATH, index=False)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x_mm, y_mm, z_mm, c=z_mm, cmap=cm.inferno, s=3, alpha=0.9)
    ax.set_title("C1 Cylindrical Surface Fracture Reconstruction")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.set_box_aspect((1, 1, SPECIMEN_HEIGHT_MM / SPECIMEN_DIAMETER_MM))
    ax.view_init(elev=20, azim=45)
    plt.tight_layout()
    plt.savefig(RECONSTRUCTION_DIR / "C1_cylinder_3d.png", dpi=220)
    plt.close(fig)


def write_metrics(view_outputs: list[ViewOutputs], unwrap_mask: np.ndarray, unwrap_skeleton: np.ndarray) -> None:
    view_histograms: list[np.ndarray] = []
    view_rows: list[dict[str, object]] = []
    total_trace_length_px = 0.0
    total_area_ratio = 0.0
    for output in view_outputs:
        skeleton = cv2.imread(str(output.skeleton_path), cv2.IMREAD_GRAYSCALE)
        _, hist = component_orientations(skeleton if skeleton is not None else np.zeros((1, 1), dtype=np.uint8))
        view_histograms.append(hist)
        view_rows.append(
            {
                "specimen_id": SPECIMEN_ID,
                "view_name": output.view_name,
                "source_name": output.source_name,
                "angle_start_deg": output.angle_start_deg,
                "angle_end_deg": output.angle_end_deg,
                "roi_area_pixels": output.roi_area_pixels,
                "fracture_area_pixels": output.fracture_area_pixels,
                "fracture_area_ratio": output.fracture_area_ratio,
                "total_trace_length_px": output.total_trace_length_px,
                "dominant_orientation_deg": output.dominant_orientation_deg,
                "branch_points": output.branch_points,
                "connected_components": output.connected_components,
            }
        )
        total_trace_length_px += output.total_trace_length_px
        total_area_ratio += output.fracture_area_ratio
    pd.DataFrame(view_rows).to_csv(VIEW_METRICS_PATH, index=False)

    unwrap_area_pixels = int(cv2.countNonZero(unwrap_mask))
    unwrap_skeleton_pixels = int(cv2.countNonZero(unwrap_skeleton))
    _, global_hist = component_orientations(unwrap_skeleton)
    global_orientation_hist = ";".join(f"{value:.2f}" for value in global_hist.tolist())
    specimen_row = {
        "specimen_id": SPECIMEN_ID,
        "views_processed": len(view_outputs),
        "total_trace_length_px": total_trace_length_px,
        "mean_fracture_area_ratio": total_area_ratio / max(1, len(view_outputs)),
        "unwrap_fracture_coverage_ratio": unwrap_area_pixels / max(1, UNWRAP_WIDTH * UNWRAP_HEIGHT),
        "axial_fraction": axial_fraction(unwrap_skeleton),
        "circumferential_fraction": circumferential_fraction(unwrap_skeleton),
        "cross_view_connected_count": count_boundary_crossings(unwrap_skeleton),
        "global_orientation_histogram": global_orientation_hist,
        "unwrap_skeleton_pixels": unwrap_skeleton_pixels,
    }
    pd.DataFrame([specimen_row]).to_csv(SPECIMEN_METRICS_PATH, index=False)


def axial_fraction(skeleton: np.ndarray) -> float:
    dominant_angle, hist = component_orientations(skeleton)
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    axial_bins = [8, 9, 10]  # around 90 degrees
    return float(hist[axial_bins].sum() / total)


def circumferential_fraction(skeleton: np.ndarray) -> float:
    dominant_angle, hist = component_orientations(skeleton)
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    circum_bins = [0, 1, 16, 17]  # around 0 / 180 degrees
    return float(hist[circum_bins].sum() / total)


def write_report(view_outputs: list[ViewOutputs]) -> None:
    specimen_metrics = pd.read_csv(SPECIMEN_METRICS_PATH).iloc[0].to_dict()
    view_metrics = pd.read_csv(VIEW_METRICS_PATH)
    lines = [
        "# C1 Processing Report",
        "",
        "## Input Summary",
        "",
        f"- Specimen ID: `{SPECIMEN_ID}`",
        f"- Input directory: `{INPUT_DIR}`",
        f"- Views processed: `{len(view_outputs)}`",
        f"- Geometry: height `{SPECIMEN_HEIGHT_MM} mm`, diameter `{SPECIMEN_DIAMETER_MM} mm`, circumference `{SPECIMEN_CIRCUMFERENCE_MM:.2f} mm`",
        "",
        "## Interference Handling",
        "",
        "- ROI masking applied to isolate the specimen surface.",
        "- Border trimming and edge-touch suppression applied for crop remnants.",
        "- Interference masks generated to suppress likely elastic-band regions.",
        "- Manual corrections are allowed only via masks under `manual_interference_masks/`.",
        "",
        "## Parameters",
        "",
        f"- Border trim ratio: `{BORDER_TRIM_RATIO}`",
        f"- Unwrap resolution: `{UNWRAP_PIXELS_PER_MM} px/mm`",
        f"- Minimum component area: `{MIN_COMPONENT_AREA}` pixels",
        f"- Minimum skeleton component pixels: `{MIN_SKELETON_COMPONENT_PIXELS}`",
        "",
        "## Per-view Results",
        "",
        "| view_name | source_name | angle_start_deg | angle_end_deg | roi_area_pixels | fracture_area_pixels | fracture_area_ratio | total_trace_length_px | dominant_orientation_deg | branch_points | connected_components |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        "",
        "## Specimen-level Metrics",
        "",
    ]
    for _, row in view_metrics.iterrows():
        lines.insert(
            -3,
            "| "
            + " | ".join(
                str(row[column])
                for column in [
                    "view_name",
                    "source_name",
                    "angle_start_deg",
                    "angle_end_deg",
                    "roi_area_pixels",
                    "fracture_area_pixels",
                    "fracture_area_ratio",
                    "total_trace_length_px",
                    "dominant_orientation_deg",
                    "branch_points",
                    "connected_components",
                ]
            )
            + " |",
        )
    for key, value in specimen_metrics.items():
        lines.append(f"- {key}: `{value}`")
    lines += [
        "",
        "## Output Files",
        "",
        f"- Manifest: `{MANIFEST_PATH}`",
        f"- Unwrapped mask: `{UNWRAP_DIR / 'C1_unwrap_mask.png'}`",
        f"- Unwrapped skeleton: `{UNWRAP_DIR / 'C1_unwrap_skeleton.png'}`",
        f"- 3D render: `{RECONSTRUCTION_DIR / 'C1_cylinder_3d.png'}`",
        f"- Point cloud: `{POINT_CLOUD_PATH}`",
        f"- Manual edits log: `{MANUAL_EDITS_PATH}`",
        "",
        "## Review Notes",
        "",
        "- Validate that elastic bands are not dominant in clean masks.",
        "- Validate that crop edges do not appear as through-going fractures.",
        "- If needed, add a manual interference mask for a specific view and rerun.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline() -> None:
    ensure_output_dirs()
    view_configs = load_view_config()
    log("=" * 80)
    log("C1 fracture extraction and cylindrical reconstruction started")
    log(f"Input directory: {INPUT_DIR}")
    log(f"Output directory: {OUTPUT_ROOT}")
    log("=" * 80)

    loaded = load_required_images()
    manifest_entries = []
    view_outputs: list[ViewOutputs] = []

    for (source_name, view_name, image_path), angle_range in zip(loaded, VIEW_ANGLE_RANGES):
        angle_start_deg, angle_end_deg = angle_range
        manifest_entries.append(
            {
                "specimen_id": SPECIMEN_ID,
                "source_name": source_name,
                "view_name": view_name,
                "renamed_file": image_path.name,
                "angle_start_deg": angle_start_deg,
                "angle_end_deg": angle_end_deg,
                "status": "processed",
            }
        )
        view_outputs.append(
            process_single_view(
                source_name=source_name,
                view_name=view_name,
                image_path=image_path,
                angle_start_deg=angle_start_deg,
                angle_end_deg=angle_end_deg,
                view_config=view_configs.get(view_name, {}),
            )
        )

    write_manifest(manifest_entries)
    log("Building cylindrical unwrap...")
    unwrap_mask, unwrap_skeleton = unwrap_views(view_outputs)
    log("Rendering 3D surface reconstruction...")
    render_3d_surface(unwrap_skeleton)
    log("Writing metrics and report...")
    write_metrics(view_outputs, unwrap_mask, unwrap_skeleton)
    write_report(view_outputs)
    log("Pipeline completed.")
    log(f"Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:  # pragma: no cover - main-guard diagnostics
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        raise
