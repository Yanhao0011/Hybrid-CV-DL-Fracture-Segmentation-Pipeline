# Contributing

Thanks for considering a contribution! This project supports
**laboratory rock-image analysis** and welcomes:

- bug reports (with a minimal reproducer);
- new rock-type adaptations (HSV ROI cuts, LAB threshold tuning,
  CV-channel hyperparameters);
- replacement deep architectures for the cross-validator (the
  framing is architecture-agnostic);
- documentation, tutorials, and example datasets.

## Issue reports

When reporting a bug, please include:

1. Python version and OS;
2. `pip freeze` output (or `requirements.txt` you used);
3. The exact command you ran;
4. The full error traceback;
5. A small image (or synthetic placeholder) that reproduces the
   problem if possible.

## Pull requests

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feature/<short-description>
   ```
2. Keep changes small and focused — one feature or fix per PR.
3. Match the existing code style (`black` formatting, descriptive
   variable names, docstrings on new functions).
4. Add or update tests when modifying numerical behaviour.
5. Update `README.md` if you change the public API or add a new
   configuration option.

## Adding a new rock type

1. Copy `specimen_configs/H50.json` to
   `specimen_configs/<your_id>.json` and edit the paths,
   `specimen_height_mm`, `specimen_diameter_mm`, and view names.
2. If the rock colour falls outside the default HSV blue-background
   inverse mask, override `detect_interference_mask` or
   `build_roi_mask` as in `paper3_runner.py` (sandstone-friendly
   monkey-patch is a worked example).
3. Tune `paper5_default_view_config.json` thresholds on one or two
   representative views before bulk processing.
4. Add a `docs_reference_<rock>_TIPS.md` summarising what you
   changed and why.

## Code of conduct

Be kind and assume good faith. Technical disagreements are welcome
when grounded in data; ad-hominem comments are not.
