"""
train.py — entry point for model training.

Usage:
    python train.py

What's happening:
  - Carves a validation split out of TRAIN_DIR at runtime (patient-level,
    fixed seed — same split every run).
  - Augmentation is applied to training patches only (flips, intensity
    scaling, Gaussian noise). Validation patches are left untouched.
  - pos_weight is computed from the training masks so BCE penalises missed
    lesions in proportion to the actual bg/fg ratio in your data.
  - Early stopping watches validation loss — the saved checkpoint is the
    best-generalising model, not just the one that fits training patches.
  - Saves training_curves.png to checkpoints/ after every run.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for servers / VS Code
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import (
    BEST_CKPT, BATCHSIZE, CHECKPOINT_DIR, CURVES_PATH, DEVICE,
    EPOCHS, LR, META_FILE, MIN_DELTA, PATIENCE, SEED, TRAIN_DIR, VAL_SPLIT,
)
from utils.dataset import MSLongitudinalDataset, split_dataset
from utils.losses import compute_pos_weight, dice_bce
from utils.model import UNet3D

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def should_retrain() -> bool:
    """
    Return True if training should run.

    Skips retraining only when a valid checkpoint already exists AND the
    EPOCHS config has not changed since the last run.

    Note: changes to architecture, data, or other hyperparameters are NOT
    detected automatically — delete checkpoints/ to force a full retrain.
    """
    if not os.path.exists(BEST_CKPT) or not os.path.exists(META_FILE):
        return True
    with open(META_FILE, "r") as f:
        meta = json.load(f)
    return meta.get("epochs") != EPOCHS


def save_checkpoint(model: torch.nn.Module, val_loss: float) -> None:
    torch.save(model.state_dict(), BEST_CKPT)
    with open(META_FILE, "w") as f:
        json.dump({"epochs": EPOCHS, "best_val_loss": val_loss}, f, indent=2)
    print(f"  💾 Best model saved (val loss: {val_loss:.4f})")


def save_curves(train_losses: list[float], val_losses: list[float]) -> None:
    """Plot and save train / val loss curves to CURVES_PATH."""
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train loss", linewidth=2)
    ax.plot(epochs, val_losses,   label="Val loss",   linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice + BCE loss")
    ax.set_title("Training curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(CURVES_PATH, dpi=150)
    plt.close(fig)
    print(f"  📈 Training curves saved → {CURVES_PATH}")


def get_mask_paths(subset: Subset) -> list[str]:
    """Extract mask file paths from a Subset for pos_weight computation."""
    dataset = subset.dataset
    return [dataset.samples[i][1] for i in subset.indices]


# ── Validation loop ────────────────────────────────────────────────────────────

def run_val(
    model: UNet3D,
    loader: DataLoader,
    pos_weight: torch.Tensor,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            losses.append(dice_bce(model(x), y, pos_weight).item())
    return float(np.mean(losses))


# ── Main training loop ─────────────────────────────────────────────────────────

def train() -> UNet3D:
    model     = UNet3D().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    if not should_retrain():
        print("✔ Loading existing checkpoint — skipping training")
        model.load_state_dict(torch.load(BEST_CKPT, map_location=DEVICE))
        return model

    print(f"🚀 Training on {DEVICE}")

    # Load full dataset (no augmentation yet — split first, then set per-subset)
    full_dataset             = MSLongitudinalDataset(TRAIN_DIR, augment=False)
    train_subset, val_subset = split_dataset(full_dataset, VAL_SPLIT, SEED)

    # Enable augmentation on training subset only by patching the underlying dataset
    # We do this by wrapping __getitem__ at the Subset level via a helper dataset
    train_subset.dataset.augment = False  # base dataset stays off
    # Instead we create a dedicated augmented dataset for training indices
    train_ds_aug = MSLongitudinalDataset(TRAIN_DIR, augment=True)
    from torch.utils.data import Subset as _Subset
    train_loader = DataLoader(
        _Subset(train_ds_aug, train_subset.indices),
        batch_size=BATCHSIZE, shuffle=True,
    )
    val_loader = DataLoader(val_subset, batch_size=BATCHSIZE, shuffle=False)

    # Compute pos_weight from training masks only (never peek at val/test)
    print("Computing pos_weight from training masks...")
    pos_weight = compute_pos_weight(get_mask_paths(train_subset))

    best_val_loss    = float("inf")
    patience_counter = 0
    train_losses: list[float] = []
    val_losses:   list[float] = []

    for epoch in range(EPOCHS):
        # ── Train ──────────────────────────────────────────────────────────────
        model.train()
        epoch_losses = []

        for x, y, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = dice_bce(model(x), y, pos_weight)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_train = float(np.mean(epoch_losses))

        # ── Validate ───────────────────────────────────────────────────────────
        avg_val = run_val(model, val_loader, pos_weight)

        train_losses.append(avg_train)
        val_losses.append(avg_val)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train: {avg_train:.4f} | "
            f"Val: {avg_val:.4f}"
        )

        # ── Early stopping on VAL loss ─────────────────────────────────────────
        if avg_val < best_val_loss - MIN_DELTA:
            best_val_loss    = avg_val
            patience_counter = 0
            save_checkpoint(model, avg_val)
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print("⏹ Early stopping triggered")
                break

    save_curves(train_losses, val_losses)

    print("✔ Loading best model weights")
    model.load_state_dict(torch.load(BEST_CKPT, map_location=DEVICE))
    return model


if __name__ == "__main__":
    train()
    print("Training complete.")
