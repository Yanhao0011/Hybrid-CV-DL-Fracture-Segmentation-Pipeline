# Hybrid CV + DL Fracture Segmentation Pipeline

A hybrid classical-computer-vision plus deep-learning pipeline for
pixel-level fracture identification on photographs of post-failure
rock-specimen surfaces, designed to work under a **small annotation
budget** (≈30 manually annotated images).

The pipeline is built around two methodological contributions:

1. **Strict-fusion rule** — restrict algorithmic pixels to a
   30-pixel morphological neighbourhood of a manual prior, lifting
   mean IoU from `0.799` (legacy union) to `0.903` in a single-line
   change.
2. **Hybrid-Segmentor (HS) cross-validator** — repurpose a 32-image
   HS fine-tune as a per-pixel confidence label *of the fused mask*
   rather than as an additive pixel source, partitioning fused
   pixels into a HS-confirmed sub-mask (precision `0.935`) and a
   HS-rejected sub-mask (precision `0.639`) without re-training.

The pipeline produces a two-tier output (high-confidence strict
mask + inclusive mask flagged for human review) plus
topology aggregates (branch counts, network maturity ratio
`r_net = n₂ / n₁`, box-counting fractal dimension, median branch
width, cylindrical unwrap, 3D surface reconstruction).

---

## 1. Pipeline overview

```
photograph (rock-specimen surface)
        │
        ▼
[ROI extraction]              HSV inverse-blue cut → largest CC
        │
        ▼
[Classical-vision channel]    CLAHE + black-hat + Canny + Frangi vesselness
[LAB-darkness channel]        CIE-L local z-score < -1.8
        │                                       │
        └──────────────┬────────────────────────┘
                       ▼
                  M_algo (algorithm-only mask)
                       │
[Manual prior]    M_prior (AnyLabeling polygons)
                       │
                       ▼
            ┌─── strict-fusion rule ───┐
            │  M_strict = M_prior ∪    │
            │   (M_algo ∩              │
            │    dilate(M_prior, R))   │   R = 30 px
            └─────────────┬────────────┘
                          │
                          ▼
[Hybrid-Segmentor]  M_HS (fine-tuned, 32 images, BCE+Dice+clDice)
                          │
                          ▼
           ┌── cross-validator overlay (±7 px) ──┐
           │  M_conf = M_strict ∩ dilate(M_HS,7) │
           │  M_rej  = M_strict \ dilate(M_HS,7) │
           └──────────────┬──────────────────────┘
                          │
                          ▼
                  Two-tier output:
                  ┌─ M_conf   (strict, ~94% precision)
                  └─ M_strict (inclusive, flagged for review)
                          │
                          ▼
            [skeletonisation + branch graph]
            [unwrap + 3D cylindrical reconstruction]
```

---

## 2. Repository layout

```
.
├── README.md                       ← you are here
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
│
├── c1_fracture_pipeline.py         ← CV engine (CLAHE, blackhat, Canny, Frangi)
├── paper3_runner.py                ← runner with rock-specific HSV ROI tweaks
├── specimen_pipeline.py            ← per-specimen orchestrator
├── hs_finetune.py                  ← HS fine-tuning + inference driver
├── hs_prepare_combined.py          ← combine manual annotations → HS dataset
├── import_annotations_to_pipeline.py  ← AnyLabeling JSON → M_prior raster
│
├── detectors/
│   └── color_darkness.py           ← CIE LAB-darkness channel (z-score)
│
├── losses/
│   └── cl_dice.py                  ← clDice topology-preserving loss
│
├── postproc/
│   └── guided_filter.py            ← Chen 2021 guided-filter post-processing
│
├── specimen_configs/
│   ├── H50.json                    ← per-specimen config templates
│   ├── H100.json
│   ├── H150.json
│   └── H200.json
│
├── paper5_default_view_config.json ← OpenCV thresholds (limestone)
├── paper3_default_view_config.json ← OpenCV thresholds (sandstone)
├── labels.txt                      ← AnyLabeling label presets
│
├── examples/                       ← user-provided images go here
└── external/
    └── hs_requirements.txt         ← Hybrid-Segmentor dependencies
```

---

## 3. Installation

### 3.1 Environment

```bash
git clone https://github.com/<your-org>/<this-repo>.git
cd <this-repo>
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Python 3.10 and 3.11.

### 3.2 Hybrid-Segmentor (deep-learning channel)

The cross-validator uses an upstream Hybrid-Segmentor checkpoint.
Clone the upstream repository next to this one:

```bash
mkdir -p external && cd external
git clone https://github.com/HybridSegmentor/Hybrid-Segmentor.git
cd Hybrid-Segmentor
pip install -r requirements.txt
cd ../..
```

Then download the pretrained checkpoint (`hs_pretrained.ckpt`) from the
upstream OneDrive link in their README and place it at:

```
./checkpoints/hs_pretrained.ckpt
```

A GPU with ≥12 GB VRAM is recommended for fine-tuning (we used an
NVIDIA RTX 4090D). CPU inference is possible but slow.

---

## 4. Quick start

### 4.1 Run the rule-based + LAB channel on your photographs

1. Place your photographs under `breakfigure/<specimen_id>/IMG_*.jpg`.
2. Create or copy a specimen config in `specimen_configs/<your_id>.json`
   (start from `H50.json`; adjust paths, view names, and
   `specimen_height_mm` / `specimen_diameter_mm`).
3. Run:

```bash
python paper3_runner.py --specimen <your_id>
```

Outputs go to `breakfigure_analysis/<your_id>/` (overlays, masks,
metrics CSV, skeleton plots).

### 4.2 Add a manual prior (AnyLabeling)

1. Open photographs in [AnyLabeling](https://github.com/vietanhdev/anylabeling)
   with `labels.txt` loaded.
2. Trace fractures as polygons labelled `crack`; trace distractors
   (sticker residue, edge shadows) as polygons labelled `jiaodai`.
3. Save the JSON next to each image.
4. Import to a raster prior:

```bash
python import_annotations_to_pipeline.py --specimen <your_id>
```

5. Re-run `paper3_runner.py`; it will now apply the strict-fusion
   rule with `R = 30` px (configurable).

### 4.3 Fine-tune Hybrid-Segmentor on your data

```bash
python hs_finetune.py --stage prepare    # build the training set
python hs_finetune.py --stage train      # fine-tune ~3 min on RTX 4090D
python hs_finetune.py --stage infer      # run on your specimens
```

The fine-tune uses the BCE + Dice + clDice tri-loss at weights
`(0.2, 0.5, 0.3)` for 30 epochs at batch size 4, learning rate
`5e-5`, on input crops of `448 × 448`. The best-validation-IoU
checkpoint is saved to `checkpoints/hs_paper5_best.ckpt`.

### 4.4 Cross-validator overlay

After both the strict-fused mask and the HS prediction are available,
the cross-validator runs automatically as part of
`paper3_runner.py`, splitting each strict-fused mask into
`M_conf` and `M_rej` and writing both as separate PNGs into
`breakfigure_analysis/<id>/`. A per-image precision report goes to
`metrics/xv_precision.csv`.

---

## 5. Configuration

### 5.1 Per-view OpenCV thresholds (`paper5_default_view_config.json`)

```jsonc
{
  "clahe_tile_grid_size": 8,
  "clahe_clip_limit": 2.0,
  "blackhat_kernel": 9,
  "canny_low": 30,
  "canny_high": 90,
  "frangi_scales": [1, 2, 3, 5],
  "frangi_threshold": 0.05,
  "min_component_area": 50,
  "max_component_aspect_ratio": 0.5,
  "lab_window_size": 201,
  "lab_z_threshold": -1.8,
  "strict_fusion_radius_px": 30,
  "xv_tolerance_px": 7,
  "guided_filter_radius": 4,
  "guided_filter_epsilon": 1e-3
}
```

### 5.2 Per-specimen config (`specimen_configs/H50.json`)

```jsonc
{
  "specimen_id": "H50",
  "input_subdir": "../breakfigure/<specimen>",
  "output_subdir": "../breakfigure_analysis/<specimen>",
  "view_config_path": "paper5_default_view_config.json",
  "image_order": ["IMG_*.jpg", ...],
  "view_names": ["<id>_view_01", ..., "<id>_view_04"],
  "view_angle_ranges": [[0,90], [90,180], [180,270], [270,360]],
  "specimen_height_mm": 50.0,
  "specimen_diameter_mm": 50.0,
  "unwrap_pixels_per_mm": 10
}
```

---

## 6. Evaluation metrics

The pipeline reports four metrics against the manual prior `M*`:

| Metric | Definition |
|---|---|
| IoU | `|M ∩ M*| / |M ∪ M*|` |
| Dice | `2|M ∩ M*| / (|M| + |M*|)` |
| F1@3 | F1 with a ±3-pixel boundary dilation tolerance |
| Precision (per sub-mask) | `|M_sub ∩ M*| / |M_sub|` |

The reported algorithm score is computed against the algorithm-only
mask without any manual-prior injection, so it is an unbiased
measure of how much the algorithm independently recovers.

---

## 7. Benchmarks on the paper5 dataset

Sixteen photographs of four grey-limestone cylinders
(50 mm × {50, 100, 150, 200} mm) manually annotated and used for
evaluation in the accompanying paper:

| Strategy | IoU | Dice | F1@3 |
|---|---:|---:|---:|
| `M_algo` (CV ∪ LAB)              | 0.040 | 0.074 | 0.120 |
| `M_fused` (legacy union)         | 0.799 | 0.876 | 0.895 |
| `M_HS` (DL standalone)           | 0.326 | 0.487 | 0.705 |
| `M_fused ∪ M_HS` (naive)         | 0.615 | 0.748 | 0.857 |
| **`M_strict`, R = 30 px**        | **0.903** | **0.937** | **0.937** |

Cross-validator sub-mask precision against the manual prior:

| Sub-mask | Precision |
|---|---:|
| HS-confirmed (`M_strict ∩ dilate(M_HS, 7)`) | **0.935** |
| HS-rejected  (`M_strict ∖ dilate(M_HS, 7)`) | 0.639 |
| Gap | **+0.296** |

---

## 8. Reproducing the paper

To reproduce the paper benchmarks from scratch:

1. Obtain the sixteen paper5 photographs (raw data available on
   request — see corresponding author below) and place under
   `breakfigure/H50`, `breakfigure/H100`, `breakfigure/H150`,
   `breakfigure/H200`.
2. Load the released manual annotations (`manual_crack_priors/`)
   into the same folders.
3. Run:

```bash
for spec in H50 H100 H150 H200; do
  python paper3_runner.py --specimen $spec
done
python hs_finetune.py --stage all
```

4. Compare numbers against §3 of the paper.

---

## 9. Citation

If you use this code or the strict-fusion / cross-validator design
in academic work, please cite:

```bibtex
@article{Ning2026Paper5,
  author  = {Ning, Yanhao and ...},
  title   = {Hybrid computer-vision and deep-learning fracture
             segmentation under a small annotation budget,
             with application to the slenderness-dependent failure
             of limestone cylinders},
  journal = {[journal placeholder]},
  year    = {2026},
  note    = {Code: \url{https://github.com/<your-org>/<this-repo>}}
}
```

Also cite the upstream Hybrid-Segmentor and clDice papers:

```bibtex
@article{Goyal2025HybridSegmentor,
  author  = {Goyal, K. and others},
  title   = {Hybrid-Segmentor: a hybrid CNN-Transformer architecture
             for crack segmentation},
  journal = {Automation in Construction},
  year    = {2025}
}

@inproceedings{Shit2021clDice,
  author    = {Shit, S. and others},
  title     = {clDice -- A novel topology-preserving loss function
               for tubular structure segmentation},
  booktitle = {CVPR},
  year      = {2021}
}
```

---

## 10. License

Code is released under the MIT License (see `LICENSE`). The
upstream Hybrid-Segmentor code in `external/Hybrid-Segmentor/`
is released under its own license; please consult the upstream
repository for terms.

---

## 11. Contact

- Maintainer: **Yanhao Ning** — `yanhaoning0011@gmail.com`
- Issues, bug reports, pull requests: please use the GitHub issue
  tracker.
- For raw paper5 data or for collaborations on new rock types,
  contact the maintainer by email.
