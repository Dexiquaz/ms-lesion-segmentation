import os
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, Subset

from config import PATCH_SIZE, PATCH_STRIDE
from utils.volume_ops import normalize, extract_patches


# ── Augmentation ───────────────────────────────────────────────────────────────

def augment(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply random augmentations to a (flair_patch, mask_patch) pair.

    All operations are applied consistently to both x and y so the mask
    stays aligned with the image. Augmentations are cheap — no interpolation.

    Operations:
        • Random flips along each of the 3 axes (50% chance each)
        • Random intensity scaling: FLAIR × U(0.9, 1.1)
        • Random Gaussian noise:   FLAIR + N(0, 0.01)

    Args:
        x:   FLAIR patch, shape (D, H, W), float32 in [0, 1].
        y:   Mask patch,  shape (D, H, W), binary float32.
        rng: numpy Generator — pass a per-dataset instance for independence.

    Returns:
        Augmented (x, y) pair as new arrays (originals not modified).
    """
    # Random flips — applied identically to image and mask
    for axis in range(3):
        if rng.random() > 0.5:
            x = np.flip(x, axis=axis).copy()
            y = np.flip(y, axis=axis).copy()

    # Intensity scaling — image only (mask is binary, scaling is meaningless)
    scale = rng.uniform(0.9, 1.1)
    x = np.clip(x * scale, 0.0, 1.0)

    # Gaussian noise — image only
    noise = rng.normal(0.0, 0.01, size=x.shape).astype(np.float32)
    x = np.clip(x + noise, 0.0, 1.0)

    return x, y


# ── Dataset ────────────────────────────────────────────────────────────────────

class MSLongitudinalDataset(Dataset):
    """
    Walks a directory tree and collects (FLAIR, mask) pairs.

    Expected layout (flexible — any nesting depth):
        root/
            <patient_id>/
                <session>/
                    *flair*.nii.gz
                    *mask*.nii.gz

    Each __getitem__ call returns one randomly sampled patch from a scan.

    Args:
        root:    Path to the dataset split directory (train/ or test/).
        augment: If True, apply random augmentations. Set True for training,
                 False for validation and inference.
    """

    def __init__(self, root: str, augment: bool = False):
        self.samples  = []
        self.augment  = augment
        self._rng     = np.random.default_rng()   # unseeded — different each run

        for patient in sorted(os.listdir(root)):   # sorted → deterministic order
            pdir = os.path.join(root, patient)
            if not os.path.isdir(pdir):
                continue

            for root2, _, files in os.walk(pdir):
                flair = mask = None
                for f in files:
                    lf = f.lower()
                    if lf.endswith(".nii.gz"):
                        if "flair" in lf:
                            flair = os.path.join(root2, f)
                        if "mask" in lf:
                            mask = os.path.join(root2, f)

                if flair and mask:
                    self.samples.append((flair, mask))

        aug_str = "augmentation ON" if augment else "augmentation OFF"
        print(f"✔ Loaded {len(self.samples)} scans from {root} ({aug_str})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        flair_p, mask_p = self.samples[idx]

        flair = normalize(nib.load(flair_p).get_fdata())
        mask  = nib.load(mask_p).get_fdata()

        f_patches = extract_patches(flair, PATCH_SIZE, PATCH_STRIDE)
        m_patches = extract_patches(mask,  PATCH_SIZE, PATCH_STRIDE)

        i  = np.random.randint(len(f_patches))
        fp = f_patches[i].astype(np.float32)
        mp = m_patches[i].astype(np.float32)

        if self.augment:
            fp, mp = augment(fp, mp, self._rng)

        x = torch.tensor(fp[None], dtype=torch.float32)  # (1, D, H, W)
        y = torch.tensor(mp[None], dtype=torch.float32)  # (1, D, H, W)

        return x, y, flair_p


# ── Train / val split ──────────────────────────────────────────────────────────

def split_dataset(
    dataset: MSLongitudinalDataset,
    val_fraction: float,
    seed: int,
) -> tuple[Subset, Subset]:
    """
    Randomly split a dataset into train and validation subsets.

    The split is patient-level (not patch-level), so no patient appears in
    both subsets. A fixed seed guarantees the same split every run.

    Args:
        dataset:      Full MSLongitudinalDataset loaded from TRAIN_DIR.
        val_fraction: Fraction of scans to hold out for validation (e.g. 0.15).
        seed:         Random seed for reproducibility.

    Returns:
        (train_subset, val_subset) — both are torch Subset objects.
    """
    n       = len(dataset)
    n_val   = max(1, int(n * val_fraction))
    n_train = n - n_val

    rng     = np.random.default_rng(seed)
    indices = rng.permutation(n).tolist()

    train_idx = indices[:n_train]
    val_idx   = indices[n_train:]

    print(f"  Split → {n_train} train / {n_val} val scans (seed={seed})")
    return Subset(dataset, train_idx), Subset(dataset, val_idx)
