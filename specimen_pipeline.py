"""Specimen-parameterised wrapper around c1_fracture_pipeline.

Usage:
    python specimen_pipeline.py --specimen C1
    python specimen_pipeline.py --specimen C2 --view-config c2_view_config.json

Reads `specimen_configs/{specimen}.json` and rebinds the module-level constants
in c1_fracture_pipeline so the same engine runs for any registered specimen.
This avoids forking the pipeline implementation while still supporting Stage C
(batch processing) and per-specimen physical dimensions / view mappings.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import c1_fracture_pipeline as engine


ROOT_DIR = Path(__file__).resolve().parent
SPECIMEN_CONFIG_DIR = ROOT_DIR / "specimen_configs"


def load_specimen_config(specimen_id: str) -> dict:
    path = SPECIMEN_CONFIG_DIR / f"{specimen_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"specimen_configs/{specimen_id}.json not found. "
            f"Copy specimen_configs/C1.json as a template and edit fields."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def apply_specimen_overrides(cfg: dict, view_config_override: Path | None = None) -> None:
    """Rebind module-level constants in c1_fracture_pipeline for this specimen."""
    engine.SPECIMEN_ID = cfg["specimen_id"]
    engine.INPUT_DIR = ROOT_DIR / cfg["input_subdir"]
    engine.OUTPUT_ROOT = ROOT_DIR / cfg["output_subdir"]

    if view_config_override is not None:
        engine.VIEW_CONFIG_PATH = Path(view_config_override)
    else:
        engine.VIEW_CONFIG_PATH = ROOT_DIR / cfg["view_config_path"]

    engine.MANUAL_MASK_DIR = engine.OUTPUT_ROOT / "manual_interference_masks"
    engine.MANUAL_CRACK_PRIOR_DIR = engine.OUTPUT_ROOT / "manual_crack_priors"
    engine.ORIGINAL_VIEWS_DIR = engine.OUTPUT_ROOT / "original_views"
    engine.RENAMED_VIEWS_DIR = engine.OUTPUT_ROOT / "renamed_views"
    engine.ROI_MASKS_DIR = engine.OUTPUT_ROOT / "roi_masks"
    engine.INTERFERENCE_MASKS_DIR = engine.OUTPUT_ROOT / "interference_masks"
    engine.PREPROCESSED_DIR = engine.OUTPUT_ROOT / "preprocessed"
    engine.RAW_MASKS_DIR = engine.OUTPUT_ROOT / "fracture_masks_raw"
    engine.CLEAN_MASKS_DIR = engine.OUTPUT_ROOT / "fracture_masks_clean"
    engine.SKELETONS_DIR = engine.OUTPUT_ROOT / "fracture_skeletons"
    engine.OVERLAYS_DIR = engine.OUTPUT_ROOT / "overlays"
    engine.UNWRAP_DIR = engine.OUTPUT_ROOT / "unwrap"
    engine.RECONSTRUCTION_DIR = engine.OUTPUT_ROOT / "reconstruction_3d"
    engine.METRICS_DIR = engine.OUTPUT_ROOT / "metrics"
    engine.LOGS_DIR = engine.OUTPUT_ROOT / "logs"
    engine.DL_MASK_DIR = engine.OUTPUT_ROOT / "dl_masks"

    engine.MANIFEST_PATH = engine.OUTPUT_ROOT / "manifest.csv"
    engine.MANUAL_EDITS_PATH = engine.LOGS_DIR / "manual_edits.md"
    engine.VIEW_METRICS_PATH = engine.METRICS_DIR / "fracture_metrics_per_view.csv"
    engine.SPECIMEN_METRICS_PATH = engine.METRICS_DIR / "fracture_metrics_per_specimen.csv"
    engine.POINT_CLOUD_PATH = engine.RECONSTRUCTION_DIR / f"{cfg['specimen_id']}_surface_points.csv"
    engine.REPORT_PATH = engine.OUTPUT_ROOT / f"{cfg['specimen_id']}_processing_report.md"

    engine.IMAGE_ORDER = list(cfg["image_order"])
    engine.VIEW_NAMES = list(cfg["view_names"])
    engine.VIEW_ANGLE_RANGES = [tuple(r) for r in cfg["view_angle_ranges"]]

    engine.SPECIMEN_HEIGHT_MM = float(cfg["specimen_height_mm"])
    engine.SPECIMEN_DIAMETER_MM = float(cfg["specimen_diameter_mm"])
    engine.SPECIMEN_RADIUS_MM = engine.SPECIMEN_DIAMETER_MM / 2.0
    engine.SPECIMEN_CIRCUMFERENCE_MM = math.pi * engine.SPECIMEN_DIAMETER_MM
    engine.UNWRAP_PIXELS_PER_MM = int(cfg["unwrap_pixels_per_mm"])
    engine.UNWRAP_WIDTH = int(round(engine.SPECIMEN_CIRCUMFERENCE_MM * engine.UNWRAP_PIXELS_PER_MM))
    engine.UNWRAP_HEIGHT = int(round(engine.SPECIMEN_HEIGHT_MM * engine.UNWRAP_PIXELS_PER_MM))


def run_for_specimen(specimen_id: str, view_config_override: Path | None = None) -> None:
    cfg = load_specimen_config(specimen_id)
    apply_specimen_overrides(cfg, view_config_override)
    engine.run_pipeline()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run fracture pipeline for any registered specimen")
    p.add_argument("--specimen", default="C1")
    p.add_argument("--view-config", default=None, help="Override view config JSON path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    view_cfg = Path(args.view_config) if args.view_config else None
    run_for_specimen(args.specimen, view_cfg)


if __name__ == "__main__":
    main()
