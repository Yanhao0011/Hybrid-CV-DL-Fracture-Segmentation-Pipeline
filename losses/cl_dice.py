"""clDice — topology-preserving loss for thin tubular structures (cracks).

Implementation follows the CVPR 2021 paper by Shit et al. and the official
reference at https://github.com/jocpae/clDice. Adapted for paper3 sandstone
crack segmentation:

    L = w_bce  * BCE(pred, target)
      + w_dice * Dice(pred, target)
      + w_topo * clDice(pred, target)

We use the "soft skeleton" approximation so the whole loss stays differentiable
end-to-end:

    soft_skel(x) = relu(x - relu(maxpool3(x) - x))   iterated k times

Then clDice is the harmonic mean of:
    Tprec = sum(soft_skel(pred) * target) / sum(soft_skel(pred))
    Tsens = sum(soft_skel(target) * pred) / sum(soft_skel(target))

A higher iteration count k gives a "deeper" skeleton (thicker structures need
more iterations). For paper3 sandstone cracks (3-8 px wide), k=5-10 is a
reasonable default.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


SMOOTH = 1.0


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Differentiable 3x3 erosion via max-pooling on the negative."""
    if img.dim() == 4:  # (N, C, H, W)
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    elif img.dim() == 5:  # 3D not used here
        raise NotImplementedError("3D erosion not supported in paper3.")
    raise ValueError(f"Unsupported tensor rank: {img.dim()}")


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """Differentiable 3x3 dilation via max-pooling."""
    if img.dim() == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    raise ValueError(f"Unsupported tensor rank: {img.dim()}")


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """Soft (differentiable) morphological skeletonization.

    Args:
        img: (N, 1, H, W) probability map in [0, 1].
        iterations: number of thinning iterations. 5-10 for paper3 crack widths.

    Returns:
        (N, 1, H, W) soft skeleton, values in [0, 1].
    """
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iterations):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        intersect = skel * delta
        skel = skel + F.relu(delta - intersect)
    return skel


def cl_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    iterations: int = 10,
    smooth: float = SMOOTH,
    apply_sigmoid: bool = True,
) -> torch.Tensor:
    """Soft clDice loss.

    Args:
        pred: (N, 1, H, W) raw logits OR sigmoid probabilities. If raw logits,
              keep apply_sigmoid=True (default).
        target: (N, 1, H, W) binary {0, 1} ground truth.
        iterations: soft skeletonization depth (5-10 for paper3).
        smooth: numerical stability constant.
        apply_sigmoid: whether to sigmoid the prediction first.

    Returns:
        Scalar loss tensor (1 - clDice).
    """
    if apply_sigmoid:
        pred = torch.sigmoid(pred)

    # Ensure (N, 1, H, W)
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)

    skel_pred = soft_skeletonize(pred, iterations)
    skel_target = soft_skeletonize(target, iterations)

    tprec = (torch.sum(skel_pred * target) + smooth) / (torch.sum(skel_pred) + smooth)
    tsens = (torch.sum(skel_target * pred) + smooth) / (torch.sum(skel_target) + smooth)
    cl_dice = 2.0 * tprec * tsens / (tprec + tsens + 1e-7)
    return 1.0 - cl_dice


def bce_dice_cldice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    w_bce: float = 0.2,
    w_dice: float = 0.5,
    w_topo: float = 0.3,
    iterations: int = 10,
    smooth: float = SMOOTH,
) -> torch.Tensor:
    """BCE + Dice + clDice tri-loss for paper3.

    Default weights tuned for sandstone cracks (paper3 v1):
        - BCE for per-pixel gradient
        - Dice for region overlap
        - clDice for topological continuity (key for thin cracks)

    Args:
        pred: (N, 1, H, W) raw logits.
        target: (N, 1, H, W) binary {0, 1}.
        w_bce, w_dice, w_topo: must sum to 1.0 (not strictly enforced).
        iterations: soft skeletonization depth.

    Returns:
        Scalar loss tensor.
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)

    target = target.float()

    # BCE on raw logits
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="mean")

    # Dice on sigmoid probabilities
    pred_sig = torch.sigmoid(pred)
    intersection = (pred_sig * target).sum()
    dice = 1.0 - (2.0 * intersection + smooth) / (pred_sig.sum() + target.sum() + smooth)

    # clDice on sigmoid probabilities (no double sigmoid)
    topo = cl_dice_loss(pred_sig, target, iterations=iterations, apply_sigmoid=False)

    return w_bce * bce + w_dice * dice + w_topo * topo


class HybridSegmentorTopologyLoss(nn.Module):
    """Drop-in replacement for Hybrid-Segmentor's DiceBCELoss that adds clDice.

    The Hybrid-Segmentor model class calls `loss_fn(pred, y, weight=0.2)` —
    keep the same signature so it can be monkey-patched without touching
    upstream code:

        from losses import HybridSegmentorTopologyLoss
        model.loss_fn = HybridSegmentorTopologyLoss(w_topo=0.3, iterations=10)

    `weight` arg of the call site is preserved as BCE weight for backward
    compatibility; if you also want to tune clDice weight per-call, modify
    the constructor instead.
    """

    def __init__(
        self,
        w_topo: float = 0.3,
        iterations: int = 10,
        smooth: float = SMOOTH,
    ) -> None:
        super().__init__()
        self.w_topo = w_topo
        self.iterations = iterations
        self.smooth = smooth

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: float = 0.2,
        smooth: int = 1,
    ) -> torch.Tensor:
        # `weight` is the BCE weight; (1 - weight) was the original Dice weight.
        # We split that (1 - weight) further between Dice and clDice by self.w_topo.
        w_bce = float(weight)
        w_remaining = 1.0 - w_bce
        w_topo = float(self.w_topo)
        # Clamp topo into [0, w_remaining] so it does not exceed the non-BCE budget
        w_topo = min(w_topo, w_remaining)
        w_dice = w_remaining - w_topo
        return bce_dice_cldice_loss(
            pred,
            target,
            w_bce=w_bce,
            w_dice=w_dice,
            w_topo=w_topo,
            iterations=self.iterations,
            smooth=float(smooth),
        )


# ---------------------------------------------------------------------------
# Smoke test (run as: python -m losses.cl_dice)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    pred = torch.randn(2, 1, 64, 64, requires_grad=True)
    target = (torch.rand(2, 1, 64, 64) > 0.97).float()
    loss = bce_dice_cldice_loss(pred, target)
    loss.backward()
    print(f"smoke test loss = {loss.item():.4f}, grad ok = {pred.grad is not None}")
