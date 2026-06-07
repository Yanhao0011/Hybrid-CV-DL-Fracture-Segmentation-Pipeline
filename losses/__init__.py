"""Composite loss functions for paper3 fracture segmentation.

Public API:
    cl_dice_loss(pred, target, ...)            -- topology-preserving loss
    bce_dice_cldice_loss(pred, target, ...)    -- BCE + Dice + clDice combination

clDice reference:
    Shit, S., Paetzold, J. C., Sekuboyina, A., Ezhov, I., Unger, A., Zhylka, A.,
    Pluim, J. P. W., Bauer, U., Menze, B. H. (2021).
    "clDice -- a Novel Topology-Preserving Loss Function for Tubular Structure
    Segmentation". CVPR 2021.
    https://github.com/jocpae/clDice

This module is independent of any specific model — drop into any PyTorch
segmentation training loop.
"""

from .cl_dice import (
    cl_dice_loss,
    soft_skeletonize,
    bce_dice_cldice_loss,
    HybridSegmentorTopologyLoss,
)

__all__ = [
    "cl_dice_loss",
    "soft_skeletonize",
    "bce_dice_cldice_loss",
    "HybridSegmentorTopologyLoss",
]
