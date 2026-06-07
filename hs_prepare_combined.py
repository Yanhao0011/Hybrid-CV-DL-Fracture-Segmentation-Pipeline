"""Build Hybrid-Segmentor combined paper3+paper5 dataset (32 images).

Source masks come from the already-imported manual_crack_priors/ PNGs that
import_annotations_to_pipeline.py produced. No re-labelling needed.

Layout (matches Hybrid_Segmentor/config.py expectations):

    hs_dataset_combined/
    ├── train/
    │   ├── IMG/  *.jpg
    │   └── GT/   *.png   (binary 0/255)
    ├── val/
    │   ├── IMG/
    │   └── GT/
    └── test/
        ├── IMG/
        └── GT/

Split policy:
    - paper3 S27 (4 views)  -> test
    - paper3 S39 view_04    -> val
    - paper5 H50 view_03    -> val
    - paper5 H200 view_01   -> val
    - everything else        -> train  (24 train / 4 val / 4 test)

Each image is resized to 448x448 (HS default for fine-tune, matches CrackSAM
benchmarks; HS config supports any size as long as it is square).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


# --- sources ----------------------------------------------------------------
# Image / mask root directories. Override via these environment variables
# before running this script (no defaults assume any specific user layout):
#   PAPER5_BREAKFIGURE_PRIMARY   primary photographs (this paper's specimens)
#   PAPER5_BREAKFIGURE_ANALYSIS  matching pipeline-output mask root
#   PAPER5_BREAKFIGURE_AUX       auxiliary photographs (optional)
#   PAPER5_BREAKFIGURE_AUX_ANA   auxiliary mask root (optional)
import os
ROOT = Path(__file__).resolve().parent
PAPER5_BREAK    = Path(os.environ.get("PAPER5_BREAKFIGURE_PRIMARY",  str(ROOT.parent / "breakfigure")))
PAPER5_ANALYSIS = Path(os.environ.get("PAPER5_BREAKFIGURE_ANALYSIS", str(ROOT.parent / "breakfigure_analysis")))
PAPER3_BREAK    = Path(os.environ.get("PAPER5_BREAKFIGURE_AUX",      str(ROOT.parent / "auxiliary_breakfigure")))
PAPER3_ANALYSIS = Path(os.environ.get("PAPER5_BREAKFIGURE_AUX_ANA",  str(ROOT.parent / "auxiliary_breakfigure_analysis")))

# (specimen_id, breakfigure_subdir, view_index_to_image_filename_map)
PAPER3_VIEWS: list[tuple[str, str, str, str]] = [
    # (id_for_filename, source_jpg_dir, source_jpg_filename, mask_view_name)
    ("S27_view_01", "27", "IMG_20260225_190402.jpg", "S27_view_01"),
    ("S27_view_02", "27", "IMG_20260225_190405.jpg", "S27_view_02"),
    ("S27_view_03", "27", "IMG_20260225_190407.jpg", "S27_view_03"),
    ("S27_view_04", "27", "IMG_20260225_190410.jpg", "S27_view_04"),
    ("S28_view_01", "28", "IMG_20260225_190244.jpg", "S28_view_01"),
    ("S28_view_02", "28", "IMG_20260225_190247.jpg", "S28_view_02"),
    ("S28_view_03", "28", "IMG_20260225_190251.jpg", "S28_view_03"),
    ("S28_view_04", "28", "IMG_20260225_190254.jpg", "S28_view_04"),
    ("S36_view_01", "36", "IMG_20260225_190124.jpg", "S36_view_01"),
    ("S36_view_02", "36", "IMG_20260225_190127.jpg", "S36_view_02"),
    ("S36_view_03", "36", "IMG_20260225_190130.jpg", "S36_view_03"),
    ("S36_view_04", "36", "IMG_20260225_190133.jpg", "S36_view_04"),
    ("S39_view_01", "39", "IMG_20260225_190008.jpg", "S39_view_01"),
    ("S39_view_02", "39", "IMG_20260225_190011.jpg", "S39_view_02"),
    ("S39_view_03", "39", "IMG_20260225_190014.jpg", "S39_view_03"),
    ("S39_view_04", "39", "IMG_20260225_190016.jpg", "S39_view_04"),
]

PAPER5_VIEWS: list[tuple[str, str, str, str]] = [
    ("H50_view_01", "DCC-50mm-4", "IMG_20260225_162645.jpg", "H50_view_01"),
    ("H50_view_02", "DCC-50mm-4", "IMG_20260225_162648.jpg", "H50_view_02"),
    ("H50_view_03", "DCC-50mm-4", "IMG_20260225_162651.jpg", "H50_view_03"),
    ("H50_view_04", "DCC-50mm-4", "IMG_20260225_162654.jpg", "H50_view_04"),
    ("H100_view_01", "DCC-100mm-4", "IMG_20260225_162457.jpg", "H100_view_01"),
    ("H100_view_02", "DCC-100mm-4", "IMG_20260225_162501.jpg", "H100_view_02"),
    ("H100_view_03", "DCC-100mm-4", "IMG_20260225_162503.jpg", "H100_view_03"),
    ("H100_view_04", "DCC-100mm-4", "IMG_20260225_162506.jpg", "H100_view_04"),
    ("H150_view_01", "DCC-150mm-5", "IMG_20260225_163007.jpg", "H150_view_01"),
    ("H150_view_02", "DCC-150mm-5", "IMG_20260225_163009.jpg", "H150_view_02"),
    ("H150_view_03", "DCC-150mm-5", "IMG_20260225_163012.jpg", "H150_view_03"),
    ("H150_view_04", "DCC-150mm-5", "IMG_20260225_163015.jpg", "H150_view_04"),
    ("H200_view_01", "DCC-200mm-4", "IMG_20260225_161727.jpg", "H200_view_01"),
    ("H200_view_02", "DCC-200mm-4", "IMG_20260225_161730.jpg", "H200_view_02"),
    ("H200_view_03", "DCC-200mm-4", "IMG_20260225_161733.jpg", "H200_view_03"),
    ("H200_view_04", "DCC-200mm-4", "IMG_20260225_161736.jpg", "H200_view_04"),
]


# --- split policy ----------------------------------------------------------
# Leave 4 of 32 for val, 4 for test, 24 for train
VAL = {
    ("S39_view_04",),   # paper3
    ("H50_view_03",),   # paper5 short stocky
    ("H200_view_01",),  # paper5 highly slender
    ("H100_view_02",),  # paper5 standard
}
TEST = {
    ("S27_view_01",),   # paper3 representative
    ("S27_view_03",),
    ("H150_view_04",),  # paper5 cross-background (grey desk)
    ("H200_view_04",),
}
# resolve to lookup
VAL_SET = {v[0] for v in VAL}
TEST_SET = {v[0] for v in TEST}


# --- destination ------------------------------------------------------------
# Destination dataset folder. Override via environment variable:
#   PAPER5_HS_DATASET_DEST
DEST_ROOT = Path(os.environ.get(
    "PAPER5_HS_DATASET_DEST", str(ROOT / "hs_dataset_combined")))
TARGET_SIZE = 448  # square; HS-friendly


def split_for(view_id: str) -> str:
    if view_id in TEST_SET:
        return "test"
    if view_id in VAL_SET:
        return "val"
    return "train"


def resize_square(img: np.ndarray, size: int, is_mask: bool = False) -> np.ndarray:
    """Square-pad then resize to (size, size).

    Maintains aspect ratio (so cracks stay anatomically correct) by padding
    the shorter dimension to match the longer, then resizing the square.
    """
    h, w = img.shape[:2]
    side = max(h, w)
    pad_top = (side - h) // 2
    pad_bot = side - h - pad_top
    pad_lt = (side - w) // 2
    pad_rt = side - w - pad_lt
    if img.ndim == 3:
        padded = cv2.copyMakeBorder(img, pad_top, pad_bot, pad_lt, pad_rt,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        padded = cv2.copyMakeBorder(img, pad_top, pad_bot, pad_lt, pad_rt,
                                    cv2.BORDER_CONSTANT, value=0)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(padded, (size, size), interpolation=interp)


def stage_view(view_tuple, break_root: Path, analysis_root: Path, specimen_prefix: str) -> bool:
    """Stage one (image, mask) pair to the dataset."""
    view_id, jpg_dir, jpg_name, mask_view = view_tuple

    # Resolve specimen analysis folder name (paper3 uses "S27" not "27")
    spec_analysis_dir_name = mask_view.split("_view_")[0]

    img_path = break_root / jpg_dir / jpg_name
    mask_path = analysis_root / spec_analysis_dir_name / "manual_crack_priors" / f"{mask_view}_crack_prior.png"

    if not img_path.exists():
        print(f"[miss] image: {img_path}")
        return False
    if not mask_path.exists():
        print(f"[miss] mask:  {mask_path}")
        return False

    img = cv2.imread(str(img_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        print(f"[err] failed reading {view_id}")
        return False
    mask = (mask > 127).astype(np.uint8) * 255

    if img.shape[:2] != mask.shape[:2]:
        print(f"[warn] {view_id}: shape mismatch image {img.shape[:2]} vs mask {mask.shape[:2]}, resizing mask")
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    img_sq = resize_square(img, TARGET_SIZE, is_mask=False)
    mask_sq = resize_square(mask, TARGET_SIZE, is_mask=True)

    split = split_for(view_id)
    out_name = f"{specimen_prefix}_{view_id}"
    img_out = DEST_ROOT / split / "IMG" / f"{out_name}.jpg"
    mask_out = DEST_ROOT / split / "GT" / f"{out_name}.png"
    img_out.parent.mkdir(parents=True, exist_ok=True)
    mask_out.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(img_out), img_sq)
    cv2.imwrite(str(mask_out), mask_sq)
    return True


def main() -> None:
    if DEST_ROOT.exists():
        shutil.rmtree(DEST_ROOT)

    print(f"Building combined dataset at: {DEST_ROOT}")
    print(f"  paper3: {len(PAPER3_VIEWS)} views")
    print(f"  paper5: {len(PAPER5_VIEWS)} views")
    print(f"  target image size: {TARGET_SIZE}x{TARGET_SIZE}")
    print()

    ok_3, miss_3 = 0, 0
    for v in PAPER3_VIEWS:
        if stage_view(v, PAPER3_BREAK, PAPER3_ANALYSIS, "p3"):
            ok_3 += 1
        else:
            miss_3 += 1

    ok_5, miss_5 = 0, 0
    for v in PAPER5_VIEWS:
        if stage_view(v, PAPER5_BREAK, PAPER5_ANALYSIS, "p5"):
            ok_5 += 1
        else:
            miss_5 += 1

    print(f"\npaper3: {ok_3} staged, {miss_3} missing")
    print(f"paper5: {ok_5} staged, {miss_5} missing")
    print(f"Total: {ok_3 + ok_5}/32")

    # Count per split
    from collections import Counter
    for split in ("train", "val", "test"):
        n_img = len(list((DEST_ROOT / split / "IMG").glob("*.jpg"))) if (DEST_ROOT / split / "IMG").exists() else 0
        n_gt = len(list((DEST_ROOT / split / "GT").glob("*.png"))) if (DEST_ROOT / split / "GT").exists() else 0
        print(f"  {split}: {n_img} images, {n_gt} masks")


if __name__ == "__main__":
    main()
