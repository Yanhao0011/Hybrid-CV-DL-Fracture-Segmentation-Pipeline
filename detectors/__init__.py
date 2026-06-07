"""Color-aware crack detectors complementing the OpenCV rule-based chain."""

from .color_darkness import (
    detect_by_lab_darkness,
    detect_by_local_color_distance,
    multi_scale_color_detect,
)

__all__ = [
    "detect_by_lab_darkness",
    "detect_by_local_color_distance",
    "multi_scale_color_detect",
]
