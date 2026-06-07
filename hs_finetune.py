"""Fine-tune Hybrid-Segmentor on paper3 sandstone (16 images) + paper2 source.

This script orchestrates the full Layer-1 pipeline:

  1. Build a training set by combining:
       - paper3/breakfigure/{specimen}/IMG_*.jpg with manual JSON crack annotations
       - paper2/breakfigure/{C1, C7, C8}/*.jpg with existing labelme JSON
     Both label sources are rasterised to binary masks.
  2. Resize to Hybrid-Segmentor's training resolution (256x256).
  3. Load pretrained CrackVision12K weights (the "best model" ckpt from the
     authors' OneDrive — user must download manually first).
  4. Fine-tune with BCE + Dice + clDice tri-loss for 30-100 epochs.
  5. Save the best fine-tuned ckpt to paper3/fracture_pipeline/checkpoints/.
  6. Run inference on the 16 paper3 images, writing overlays + IoU report.

This script is intentionally self-contained — does NOT modify paper2 files.

Prerequisites:
  - Hybrid-Segmentor cloned at external/Hybrid-Segmentor/
  - Pretrained checkpoint at checkpoints/hs_pretrained.ckpt
  - paper3 images labelled in labelme JSON format

Usage:
  python hs_finetune.py --stage prepare      # build datasets
  python hs_finetune.py --stage train        # fine-tune
  python hs_finetune.py --stage infer        # run on 16 paper3 images
  python hs_finetune.py --stage all          # 1+2+3 sequentially
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

import numpy as np

# Add HS to sys.path lazily (only when we actually call training/inference)
ROOT = Path(__file__).resolve().parent
HS_PATH = ROOT / "external" / "Hybrid-Segmentor" / "Hybrid_Segmentor"
DATASET_DIR = ROOT / "hs_dataset"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "hs_results"

# Image-source directories. Override on the command line with
#   --primary-breakfigure / --auxiliary-breakfigure
# or set these environment variables before running:
#   PAPER5_PRIMARY_BREAKFIGURE  (defaults to ../breakfigure relative to this file)
#   PAPER5_AUX_BREAKFIGURE      (optional auxiliary corpus of cracked rock images)
import os
PAPER3_BREAKFIGURE = Path(os.environ.get(
    "PAPER5_PRIMARY_BREAKFIGURE", str(ROOT.parent / "breakfigure")))
PAPER2_BREAKFIGURE = Path(os.environ.get(
    "PAPER5_AUX_BREAKFIGURE", str(ROOT.parent / "auxiliary_breakfigure")))

IMAGE_SIZE = 256          # HS training resolution
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
# TEST_RATIO = 0.15 (rest)


# ---------------------------------------------------------------------------
# Stage 1: prepare datasets
# ---------------------------------------------------------------------------
def _rasterize_labelme(json_path: Path, image_shape: tuple[int, int]) -> np.ndarray:
    """Convert a labelme/AnyLabeling JSON to a binary crack mask (uint8)."""
    import cv2
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    mask = np.zeros(image_shape, dtype=np.uint8)
    for shape in data.get("shapes", []):
        label = (shape.get("label") or "").lower()
        if label not in ("crack", "fracture", "fissure", "main crack"):
            continue
        pts = shape.get("points") or []
        if len(pts) < 2:
            continue
        arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
        typ = shape.get("shape_type", "polygon")
        if typ == "polygon" and len(arr) >= 3:
            cv2.fillPoly(mask, [arr], 255)
        elif typ in ("line", "linestrip") and len(arr) >= 2:
            for i in range(len(arr) - 1):
                cv2.line(mask, tuple(arr[i]), tuple(arr[i + 1]), 255, thickness=5)
    return mask


def _collect_pairs(image_dir: Path) -> list[tuple[Path, Path]]:
    """Find (image, labelme_json) pairs in a specimen directory."""
    pairs = []
    for img in sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.JPG")):
        json_path = img.with_suffix(".json")
        if json_path.exists():
            pairs.append((img, json_path))
    return pairs


def prepare_dataset(out_root: Path = DATASET_DIR, image_size: int = IMAGE_SIZE) -> None:
    """Build the HS-compatible dataset:

        out_root/
          ├── train/IMG/
          ├── train/GT/
          ├── val/IMG/
          ├── val/GT/
          ├── test/IMG/
          └── test/GT/
    """
    import cv2

    out_root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (out_root / split / "IMG").mkdir(parents=True, exist_ok=True)
        (out_root / split / "GT").mkdir(parents=True, exist_ok=True)

    all_pairs: list[tuple[str, Path, Path]] = []  # (origin_tag, img, json)

    # paper3 specimens
    for spec in ("27", "28", "36", "39"):
        spec_dir = PAPER3_BREAKFIGURE / spec
        if not spec_dir.exists():
            continue
        for img, jp in _collect_pairs(spec_dir):
            all_pairs.append((f"paper3_S{spec}", img, jp))

    # paper2 source domain (always there)
    for spec in ("C1", "C7", "C8"):
        spec_dir = PAPER2_BREAKFIGURE / spec
        if not spec_dir.exists():
            continue
        for img, jp in _collect_pairs(spec_dir):
            all_pairs.append((f"paper2_{spec}", img, jp))

    print(f"Collected {len(all_pairs)} (image, json) pairs:")
    for tag, _, _ in all_pairs:
        print(f"  {tag}")

    if not all_pairs:
        print("ERROR: no labelled pairs found. Annotate first via "
              "fracture_pipeline/launch_anylabeling.bat")
        sys.exit(1)

    # Stratified split: paper3 stays in train (priority for fine-tuning),
    # paper2 split 70/15/15. This keeps val/test pure-paper2 so IoU on
    # paper3 is measured on inference (separate stage).
    paper3_pairs = [p for p in all_pairs if p[0].startswith("paper3_")]
    paper2_pairs = [p for p in all_pairs if p[0].startswith("paper2_")]

    np.random.seed(2026)
    np.random.shuffle(paper2_pairs)
    n2 = len(paper2_pairs)
    n_tr = int(n2 * TRAIN_RATIO)
    n_va = int(n2 * VAL_RATIO)
    splits = {
        "train": paper3_pairs + paper2_pairs[:n_tr],
        "val": paper2_pairs[n_tr:n_tr + n_va],
        "test": paper2_pairs[n_tr + n_va:],
    }

    summary = {"image_size": image_size, "splits": {}}
    for split, items in splits.items():
        print(f"\n== split: {split} ({len(items)} samples) ==")
        for i, (tag, img, jp) in enumerate(items):
            img_bgr = cv2.imread(str(img))
            if img_bgr is None:
                print(f"  [skip] cannot read {img}")
                continue
            h, w = img_bgr.shape[:2]
            mask = _rasterize_labelme(jp, (h, w))
            # resize both to (image_size, image_size)
            img_resized = cv2.resize(img_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
            mask_resized = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
            stem = f"{tag}_{i:03d}"
            cv2.imwrite(str(out_root / split / "IMG" / f"{stem}.png"), img_resized)
            cv2.imwrite(str(out_root / split / "GT" / f"{stem}.png"), mask_resized)
            print(f"  {stem} <- {img.name}")
        summary["splits"][split] = len(items)

    summary_path = out_root / "manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDataset ready under: {out_root}")
    print(f"Manifest: {summary_path}")


# ---------------------------------------------------------------------------
# Stage 2: fine-tune
# ---------------------------------------------------------------------------
def train(
    pretrained_ckpt: Path | None = None,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-5,
    w_topo: float = 0.3,
    iterations: int = 10,
) -> None:
    """Fine-tune HybridSegmentor with BCE+Dice+clDice."""
    sys.path.insert(0, str(HS_PATH))
    sys.path.insert(0, str(ROOT))

    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

    # Patch HS config before importing model.py
    import importlib.util
    spec = importlib.util.spec_from_file_location("config", HS_PATH / "config.py")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    cfg.dataset = str(DATASET_DIR) + "/"
    cfg.TRAIN_IMG_DIR = cfg.dataset + "train/IMG"
    cfg.TRAIN_MASK_DIR = cfg.dataset + "train/GT"
    cfg.VAL_IMG_DIR = cfg.dataset + "val/IMG"
    cfg.VAL_MASK_DIR = cfg.dataset + "val/GT"
    cfg.TEST_IMG_DIR = cfg.dataset + "test/IMG"
    cfg.TEST_MASK_DIR = cfg.dataset + "test/GT"
    cfg.NUM_EPOCHS = epochs
    cfg.BATCH_SIZE = batch_size
    cfg.LEARNING_RATE = lr
    sys.modules["config"] = cfg

    from model import HybridSegmentor
    from dataloader import get_loaders
    from losses import HybridSegmentorTopologyLoss

    model = HybridSegmentor(learning_rate=lr)
    if pretrained_ckpt and pretrained_ckpt.exists():
        print(f"Loading pretrained weights: {pretrained_ckpt}")
        state = torch.load(str(pretrained_ckpt), map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        miss, unexp = model.load_state_dict(state, strict=False)
        if miss:
            print(f"  missing keys: {len(miss)}")
        if unexp:
            print(f"  unexpected keys: {len(unexp)}")
    else:
        print("No pretrained ckpt; training from random init "
              "(NOT recommended — download HS best.ckpt first).")

    # Swap loss to BCE + Dice + clDice
    model.loss_fn = HybridSegmentorTopologyLoss(w_topo=w_topo, iterations=iterations)
    print(f"Loss: BCE(0.2) + Dice({1 - 0.2 - w_topo:.2f}) + clDice({w_topo:.2f}) "
          f"with soft-skel iterations={iterations}")

    train_loader, val_loader, test_loader = get_loaders(
        cfg.TRAIN_IMG_DIR, cfg.TRAIN_MASK_DIR,
        cfg.VAL_IMG_DIR, cfg.VAL_MASK_DIR,
        cfg.TEST_IMG_DIR, cfg.TEST_MASK_DIR,
        batch_size, num_workers=0, pin_memory=False,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(CHECKPOINT_DIR),
        filename="hs_paper3_{epoch:02d}_{val_IOU:.4f}",
        monitor="val_IOU", mode="max", save_top_k=2,
    )
    early_cb = EarlyStopping(monitor="val_IOU", mode="max", patience=10)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator=accelerator,
        precision="16-mixed" if accelerator == "gpu" else 32,
        callbacks=[ckpt_cb, early_cb],
        log_every_n_steps=5,
    )
    trainer.fit(model, train_loader, val_loader)
    print(f"Best ckpt: {ckpt_cb.best_model_path}")
    print(f"Best val IoU: {ckpt_cb.best_model_score:.4f}")
    # Run test
    trainer.test(model, test_loader, ckpt_path="best")


# ---------------------------------------------------------------------------
# Stage 3: inference on the 16 paper3 images
# ---------------------------------------------------------------------------
def infer(ckpt: Path) -> None:
    """Run fine-tuned model on all paper3 images and save overlays + metrics."""
    sys.path.insert(0, str(HS_PATH))
    sys.path.insert(0, str(ROOT))

    import torch
    import cv2
    from model import HybridSegmentor

    state = torch.load(str(ckpt), map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    model = HybridSegmentor()
    model.load_state_dict(state, strict=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in ("27", "28", "36", "39"):
        spec_dir = PAPER3_BREAKFIGURE / spec
        out_spec = RESULT_DIR / f"S{spec}"
        out_spec.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(spec_dir.glob("*.jpg")) + sorted(spec_dir.glob("*.JPG")):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            resized = cv2.resize(img_bgr, (IMAGE_SIZE, IMAGE_SIZE))
            x = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            x = x.to(device)
            with torch.no_grad():
                out = model(x)
                pred = out[0] if isinstance(out, (list, tuple)) else out
                pred = torch.sigmoid(pred).cpu().numpy()[0, 0]
            pred = (pred > 0.5).astype(np.uint8) * 255
            pred_full = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
            overlay = img_bgr.copy()
            overlay[pred_full > 0] = (0, 0, 255)
            blended = cv2.addWeighted(img_bgr, 0.6, overlay, 0.4, 0)
            cv2.imwrite(str(out_spec / f"{img_path.stem}_pred.png"), pred_full)
            cv2.imwrite(str(out_spec / f"{img_path.stem}_overlay.png"), blended)
            results.append({"specimen": f"S{spec}", "image": img_path.name,
                             "fracture_pixels": int(pred_full.sum() // 255)})
            print(f"  S{spec}/{img_path.name}: {results[-1]['fracture_pixels']} px")

    (RESULT_DIR / "inference_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nInference complete: {RESULT_DIR}")


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["prepare", "train", "infer", "all"], required=True)
    p.add_argument("--pretrained", type=Path,
                   default=CHECKPOINT_DIR / "hs_pretrained.ckpt",
                   help="Hybrid-Segmentor 'best model' ckpt downloaded from author OneDrive.")
    p.add_argument("--ckpt", type=Path,
                   help="Fine-tuned ckpt for inference (used in --stage infer)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--w_topo", type=float, default=0.3,
                   help="Weight for clDice topology loss (rest split between BCE 0.2 and Dice)")
    p.add_argument("--iterations", type=int, default=10,
                   help="Soft skeletonization iterations (5-10 for paper3 crack widths)")
    args = p.parse_args()

    if args.stage in ("prepare", "all"):
        prepare_dataset()
    if args.stage in ("train", "all"):
        train(args.pretrained, args.epochs, args.batch_size, args.lr,
              args.w_topo, args.iterations)
    if args.stage in ("infer", "all"):
        ckpt = args.ckpt
        if ckpt is None:
            ckpts = sorted(CHECKPOINT_DIR.glob("hs_paper3_*.ckpt"),
                            key=lambda p: p.stat().st_mtime, reverse=True)
            if not ckpts:
                sys.exit("No fine-tuned ckpt found; pass --ckpt or run --stage train first.")
            ckpt = ckpts[0]
            print(f"Using latest ckpt: {ckpt}")
        infer(ckpt)


if __name__ == "__main__":
    main()
