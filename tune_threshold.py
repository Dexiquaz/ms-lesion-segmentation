"""
tune_threshold.py — find the optimal binarisation threshold on the val set.

Run AFTER train.py and BEFORE inference.py + evaluate.py.

Usage:
    python tune_threshold.py

Why this matters:
    The model outputs a probability map in [0, 1]. To get a binary lesion mask
    you need to pick a cutoff. The default 0.5 is almost never optimal for
    imbalanced medical data — the model is often miscalibrated toward low
    probabilities because lesion voxels are rare during training.

    This script:
        1. Runs full-volume MC inference on the validation patients.
        2. Sweeps thresholds from THRESHOLD_SWEEP_MIN to THRESHOLD_SWEEP_MAX.
        3. Picks the threshold that maximises mean Dice across val patients.
        4. Saves the best threshold to checkpoints/meta.json so evaluate.py
           loads it automatically — no manual config edits needed.
        5. Saves a threshold_sweep.png plot so you can see the Dice curve.

    The val set is used (not test) so the threshold choice doesn't leak
    test information — your test metrics remain unbiased.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    BEST_CKPT, DEVICE, MC_RUNS, META_FILE, MIN_LESION_VOXELS,
    OUTPUT_DIR, PATCH_SIZE, PATCH_STRIDE, SEED, THRESHOLD_PLOT,
    THRESHOLD_SWEEP_MAX, THRESHOLD_SWEEP_MIN, THRESHOLD_SWEEP_STEP,
    TRAIN_DIR, VAL_SPLIT,
)
from utils.dataset import MSLongitudinalDataset, split_dataset
from utils.model import UNet3D
from utils.volume_ops import extract_patches, normalize, reconstruct_volume


# ── Inference (reused from inference.py, val set only) ─────────────────────────

def val_mc_inference(
    model: UNet3D,
    flair_path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run MC-Dropout inference on a single FLAIR volume.

    Returns (mean_prob_map, gt_mask_not_needed) — we only need the prob map
    here; ground truth is loaded separately for metric computation.

    Args:
        model:      Trained UNet3D with best weights loaded.
        flair_path: Path to a FLAIR .nii.gz file.

    Returns:
        mean_vol — mean probability map, same shape as input volume.
    """
    flair   = normalize(nib.load(flair_path).get_fdata())
    patches = extract_patches(flair, PATCH_SIZE, PATCH_STRIDE)

    model.eval()
    model.apply(lambda m: m.train() if isinstance(m, nn.Dropout3d) else None)

    mean_patches = []
    with torch.no_grad():
        for p in patches:
            x    = torch.tensor(p[None, None], dtype=torch.float32).to(DEVICE)
            preds = np.stack([
                torch.sigmoid(model(x)).cpu().numpy()[0, 0]
                for _ in range(MC_RUNS)
            ])
            mean_patches.append(preds.mean(0))

    return reconstruct_volume(mean_patches, flair.shape, PATCH_SIZE, PATCH_STRIDE)


# ── Dice (same formula as evaluate.py, no dependency to avoid circular imports) ─

def dice_score(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    inter = (pred_bin * gt_bin).sum()
    denom = pred_bin.sum() + gt_bin.sum()
    if denom == 0:
        return 1.0
    return float(2 * inter / denom)


# ── Threshold sweep ────────────────────────────────────────────────────────────

def sweep(
    prob_maps: list[np.ndarray],
    gt_masks:  list[np.ndarray],
) -> tuple[float, list[float], list[float]]:
    """
    Sweep thresholds and return the one that maximises mean Dice.

    Args:
        prob_maps: List of probability maps (one per val patient).
        gt_masks:  Corresponding binary ground-truth masks.

    Returns:
        (best_threshold, thresholds_list, mean_dice_per_threshold)
    """
    thresholds = np.arange(
        THRESHOLD_SWEEP_MIN,
        THRESHOLD_SWEEP_MAX + THRESHOLD_SWEEP_STEP / 2,
        THRESHOLD_SWEEP_STEP,
    )
    mean_dices = []

    for t in thresholds:
        dices = [
            dice_score((prob >= t).astype(np.uint8), gt)
            for prob, gt in zip(prob_maps, gt_masks)
        ]
        mean_dices.append(float(np.mean(dices)))

    best_idx = int(np.argmax(mean_dices))
    best_t   = float(thresholds[best_idx])

    return best_t, thresholds.tolist(), mean_dices


def save_sweep_plot(
    thresholds: list[float],
    mean_dices: list[float],
    best_t: float,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, mean_dices, linewidth=2, color="#4C72B0", marker="o", markersize=4)
    ax.axvline(best_t, color="#C44E52", linestyle="--", linewidth=1.5,
               label=f"Best threshold = {best_t:.2f}")
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=1.2,
               label="Default threshold = 0.50")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Mean Dice (val set)")
    ax.set_title("Threshold sweep on validation set")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(THRESHOLD_PLOT, dpi=150)
    plt.close(fig)
    print(f"  📈 Sweep plot saved → {THRESHOLD_PLOT}")


def save_threshold(best_t: float) -> None:
    """Write best threshold into meta.json alongside existing keys."""
    meta = {}
    if os.path.exists(META_FILE):
        with open(META_FILE, "r") as f:
            meta = json.load(f)

    meta["best_threshold"] = best_t

    with open(META_FILE, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  💾 Best threshold {best_t:.2f} saved → {META_FILE}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load model
    model = UNet3D().to(DEVICE)
    model.load_state_dict(torch.load(BEST_CKPT, map_location=DEVICE))
    print(f"✔ Loaded weights from {BEST_CKPT}")

    # Reconstruct the same val split used during training
    full_dataset             = MSLongitudinalDataset(TRAIN_DIR, augment=False)
    _, val_subset            = split_dataset(full_dataset, VAL_SPLIT, SEED)
    val_samples              = [full_dataset.samples[i] for i in val_subset.indices]

    print(f"Running inference on {len(val_samples)} val patients...")

    prob_maps = []
    gt_masks  = []

    for flair_path, mask_path in tqdm(val_samples, desc="Val inference"):
        prob_maps.append(val_mc_inference(model, flair_path))
        gt_masks.append((nib.load(mask_path).get_fdata() > 0).astype(np.uint8))

    print(f"\nSweeping thresholds "
          f"[{THRESHOLD_SWEEP_MIN:.2f} → {THRESHOLD_SWEEP_MAX:.2f}, "
          f"step {THRESHOLD_SWEEP_STEP:.2f}]...")

    best_t, thresholds, mean_dices = sweep(prob_maps, gt_masks)

    print(f"\n── Results ──────────────────────────────────────────────────────")
    for t, d in zip(thresholds, mean_dices):
        marker = "  ◄ best" if abs(t - best_t) < 1e-6 else ""
        print(f"  threshold {t:.2f}  →  mean Dice {d:.4f}{marker}")

    print(f"\n✔ Best threshold: {best_t:.2f}  "
          f"(Dice {mean_dices[int(np.argmax(mean_dices))]:.4f} "
          f"vs default-0.5 Dice "
          f"{mean_dices[min(range(len(thresholds)), key=lambda i: abs(thresholds[i]-0.5))]:.4f})")

    save_sweep_plot(thresholds, mean_dices, best_t)
    save_threshold(best_t)
    print("\n✔ Threshold tuning complete.")
