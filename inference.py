"""
inference.py — run MC-Dropout inference on the test set.

Usage:
    python inference.py

Outputs (per patient, saved to outputs/<patient_id>/):
    flair.nii.gz        — normalised FLAIR volume
    mean_prob.nii.gz    — mean lesion probability across MC runs
    uncertainty.nii.gz  — voxel-wise variance across MC runs
"""

import os

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    BEST_CKPT, DEVICE, MC_RUNS, OUTPUT_DIR,
    PATCH_SIZE, PATCH_STRIDE, TEST_DIR,
)
from utils.dataset import MSLongitudinalDataset
from utils.model import UNet3D
from utils.volume_ops import extract_patches, normalize, reconstruct_volume

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── MC-Dropout inference ───────────────────────────────────────────────────────

def full_volume_mc_inference(
    model: UNet3D,
    flair_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run MC-Dropout inference on a single FLAIR volume.

    Dropout layers are kept active during inference to sample MC predictions.

    Args:
        model:      Trained UNet3D (loaded with best weights).
        flair_path: Path to the FLAIR .nii.gz file.

    Returns:
        flair     — normalised input volume
        mean_vol  — mean predicted probability map
        var_vol   — voxel-wise variance (uncertainty)
    """
    flair   = normalize(nib.load(flair_path).get_fdata())
    patches = extract_patches(flair, PATCH_SIZE, PATCH_STRIDE)

    mean_patches: list[np.ndarray] = []
    var_patches:  list[np.ndarray] = []

    # Keep model in eval mode but activate Dropout3d for MC sampling
    model.eval()
    model.apply(lambda m: m.train() if isinstance(m, nn.Dropout3d) else None)

    with torch.no_grad():
        for p in patches:
            x    = torch.tensor(p[None, None], dtype=torch.float32).to(DEVICE)
            preds = np.stack([
                torch.sigmoid(model(x)).cpu().numpy()[0, 0]
                for _ in range(MC_RUNS)
            ])
            mean_patches.append(preds.mean(0))
            var_patches.append(preds.var(0))

    mean_vol = reconstruct_volume(mean_patches, flair.shape, PATCH_SIZE, PATCH_STRIDE)
    var_vol  = reconstruct_volume(var_patches,  flair.shape, PATCH_SIZE, PATCH_STRIDE)

    return flair, mean_vol, var_vol


def save_outputs(pid: str, flair: np.ndarray, mean: np.ndarray, var: np.ndarray) -> None:
    out_dir = os.path.join(OUTPUT_DIR, pid)
    os.makedirs(out_dir, exist_ok=True)

    affine = np.eye(4)
    nib.save(nib.Nifti1Image(flair.astype(np.float32), affine), os.path.join(out_dir, "flair.nii.gz"))
    nib.save(nib.Nifti1Image(mean.astype(np.float32),  affine), os.path.join(out_dir, "mean_prob.nii.gz"))
    nib.save(nib.Nifti1Image(var.astype(np.float32),   affine), os.path.join(out_dir, "uncertainty.nii.gz"))


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = UNet3D().to(DEVICE)
    model.load_state_dict(torch.load(BEST_CKPT, map_location=DEVICE))
    print(f"✔ Loaded weights from {BEST_CKPT}")

    test_ds = MSLongitudinalDataset(TEST_DIR)

    for _, _, flair_path in tqdm(test_ds, desc="Inference"):
        pid = os.path.basename(os.path.dirname(flair_path))
        flair, mean, var = full_volume_mc_inference(model, flair_path)
        save_outputs(pid, flair, mean, var)
        print(f"  Saved outputs for patient: {pid}")

    print("✔ Inference complete — results in", OUTPUT_DIR)
