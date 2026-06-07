"""Import AnyLabeling annotations directly into specimen analysis dirs.

For each specimen with annotations under `breakfigure/{specimen}/*.json`:
  1. Rasterize 'crack' / 'fracture' / 'fissure' shapes  → manual_crack_priors/{view}_crack_prior.png
  2. Rasterize 'tape' / 'jiaodai' / 'interference' shapes → manual_interference_masks/{view}_manual_mask.png
  3. Optionally also export to dataset/ for future DL training (--export-dataset)

The view_name mapping comes from specimen_configs/{specimen}.json (image_order ↔ view_names).

Usage:
    python import_annotations_to_pipeline.py --specimen C7
    python import_annotations_to_pipeline.py --specimens C7 C8 --export-dataset
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
CRACK_LABELS = {"crack", "fracture", "fissure"}
TAPE_LABELS = {"tape", "jiaodai", "interference", "tap"}


def load_specimen_cfg(specimen: str) -> dict:
    return json.loads((ROOT / "specimen_configs" / f"{specimen}.json").read_text(encoding="utf-8"))


def rasterize_shape(mask: np.ndarray, shape: dict) -> None:
    pts = shape.get("points") or []
    if len(pts) < 1:
        return
    arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
    typ = shape.get("shape_type", "polygon")
    if typ == "polygon" and len(arr) >= 3:
        cv2.fillPoly(mask, [arr], 255)
    elif typ in ("line", "linestrip") and len(arr) >= 2:
        for i in range(len(arr) - 1):
            cv2.line(mask, tuple(arr[i]), tuple(arr[i + 1]), 255, thickness=5)
    elif typ == "rectangle" and len(arr) >= 2:
        cv2.rectangle(mask, tuple(arr[0]), tuple(arr[1]), 255, thickness=-1)
    elif typ == "point":
        for p in arr:
            cv2.circle(mask, tuple(p), 4, 255, -1)


def import_specimen(specimen: str, export_dataset: bool = False, dataset_dir: Path | None = None) -> dict:
    cfg = load_specimen_cfg(specimen)
    in_dir = ROOT / cfg["input_subdir"]
    out_root = ROOT / cfg["output_subdir"]
    image_order = list(cfg["image_order"])
    view_names = list(cfg["view_names"])
    mapping = dict(zip(image_order, view_names))

    prior_dir = out_root / "manual_crack_priors"
    interf_dir = out_root / "manual_interference_masks"
    prior_dir.mkdir(parents=True, exist_ok=True)
    interf_dir.mkdir(parents=True, exist_ok=True)

    counts = {"json": 0, "crack_shapes": 0, "tape_shapes": 0, "no_match": 0}

    for jp in sorted(in_dir.glob("*.json")):
        data = json.loads(jp.read_text(encoding="utf-8"))
        img_name = data.get("imagePath")
        if img_name not in mapping:
            counts["no_match"] += 1
            print(f"  [skip] {jp.name}: imagePath '{img_name}' not in image_order")
            continue
        view = mapping[img_name]
        H = int(data.get("imageHeight") or 0)
        W = int(data.get("imageWidth") or 0)
        if H == 0 or W == 0:
            # fall back to reading the image
            img = cv2.imread(str(in_dir / img_name))
            if img is None:
                continue
            H, W = img.shape[:2]

        crack_mask = np.zeros((H, W), dtype=np.uint8)
        tape_mask = np.zeros((H, W), dtype=np.uint8)

        for shape in data.get("shapes", []):
            lbl = (shape.get("label") or "").lower().strip()
            if lbl in CRACK_LABELS:
                rasterize_shape(crack_mask, shape)
                counts["crack_shapes"] += 1
            elif lbl in TAPE_LABELS:
                rasterize_shape(tape_mask, shape)
                counts["tape_shapes"] += 1

        # Write priors
        cv2.imwrite(str(prior_dir / f"{view}_crack_prior.png"), crack_mask)
        # Manual interference: OR with any existing config-rect-generated mask
        existing_path = interf_dir / f"{view}_manual_mask.png"
        existing = None
        if existing_path.exists():
            existing = cv2.imread(str(existing_path), cv2.IMREAD_GRAYSCALE)
            if existing is not None and existing.shape != (H, W):
                existing = cv2.resize(existing, (W, H), interpolation=cv2.INTER_NEAREST)
                _, existing = cv2.threshold(existing, 127, 255, cv2.THRESH_BINARY)
        merged_tape = tape_mask if existing is None else cv2.bitwise_or(tape_mask, existing)
        cv2.imwrite(str(existing_path), merged_tape)
        counts["json"] += 1
        ncrack = int((crack_mask > 0).sum())
        ntape = int((merged_tape > 0).sum())
        print(f"  {jp.name} -> {view}: crack px={ncrack}, tape px={ntape}")

        # Optional: also drop image + crack mask into dataset/ for future DL
        if export_dataset and dataset_dir is not None:
            img_out = dataset_dir / "images" / f"{specimen}_{view}{Path(img_name).suffix.lower()}"
            msk_out = dataset_dir / "masks" / f"{specimen}_{view}.png"
            img_out.parent.mkdir(parents=True, exist_ok=True)
            msk_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(in_dir / img_name, img_out)
            cv2.imwrite(str(msk_out), crack_mask)

    print(f"  [{specimen}] {counts['json']} JSONs imported, {counts['crack_shapes']} crack shapes, {counts['tape_shapes']} tape shapes")
    return counts


def main() -> None:
    p = argparse.ArgumentParser()
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--specimen")
    grp.add_argument("--specimens", nargs="*")
    p.add_argument("--export-dataset", action="store_true",
                   help="Also write image+mask pairs to dataset/ for DL training")
    p.add_argument("--dataset-dir", default="dataset/all")
    args = p.parse_args()
    targets = args.specimens or ([args.specimen] if args.specimen else ["C1", "C7", "C8"])

    ds_dir = ROOT / args.dataset_dir if args.export_dataset else None
    for sid in targets:
        print(f"\n=== Importing annotations for {sid} ===")
        import_specimen(sid, export_dataset=args.export_dataset, dataset_dir=ds_dir)


if __name__ == "__main__":
    main()
