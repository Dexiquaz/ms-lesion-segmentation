import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from utils.volume_ops import normalize


def compute_pos_weight(mask_paths: list[str], cap: float = 50.0) -> torch.Tensor:
    """
    Estimate the background-to-lesion voxel ratio across a set of masks.

    This becomes the pos_weight argument to BCEWithLogitsLoss, which up-weights
    the loss on lesion voxels proportionally. Without this, the model learns to
    predict all-background (which is technically ~98% accurate) and never fires
    on actual lesions.

    Args:
        mask_paths: List of paths to ground-truth mask .nii.gz files.
        cap:        Maximum allowed weight — prevents extreme values in cases
                    where one scan has almost no lesions at all. 50 is a
                    reasonable upper bound for MS lesion data.

    Returns:
        Scalar tensor suitable for BCEWithLogitsLoss(pos_weight=...).

    Example:
        >>> w = compute_pos_weight([s[1] for s in dataset.samples])
        >>> loss_fn = lambda logits, gt: dice_bce(logits, gt, pos_weight=w)
    """
    total_bg = total_fg = 0

    for p in mask_paths:
        m = nib.load(p).get_fdata()
        total_fg += m.sum()
        total_bg += (m == 0).sum()

    if total_fg == 0:
        raise ValueError(
            "No lesion voxels found across all masks — check your mask files."
        )

    ratio = total_bg / total_fg
    weight = min(ratio, cap)
    print(f"  pos_weight = {ratio:.1f} (bg/fg ratio), capped at {weight:.1f}")
    return torch.tensor([weight], dtype=torch.float32)


def dice_bce(
    logits: torch.Tensor,
    gt: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Combined Dice + Binary Cross-Entropy loss.

    Dice handles the class imbalance at the volume level (rewards overlap).
    BCE with pos_weight handles it at the voxel level (penalises missed lesions).
    Together they give stable gradients even when lesions are <2% of voxels.

    Args:
        logits:     Raw model output (before sigmoid), shape (B, 1, D, H, W).
        gt:         Ground-truth binary mask, same shape.
        pos_weight: Optional scalar tensor from compute_pos_weight(). If None,
                    plain unweighted BCE is used (original behaviour).

    Returns:
        Scalar loss tensor.
    """
    p = torch.sigmoid(logits)

    # Dice loss
    inter     = (p * gt).sum()
    dice_loss = 1 - (2 * inter + 1e-5) / (p.sum() + gt.sum() + 1e-5)

    # BCE loss — move pos_weight to same device as logits if provided
    if pos_weight is not None:
        pw = pos_weight.to(logits.device)
    else:
        pw = None

    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pw)(logits, gt)

    return bce_loss + dice_loss
