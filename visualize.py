"""
visualize.py — interactive slice viewer for MS lesion segmentation outputs.

Usage:
    python visualize.py

Layout (2 × 3 grid):
    [0,0] FLAIR             [0,1] Lesion Probability   [0,2] Binary Prediction
    [1,0] Ground Truth      [1,1] Uncertainty           [1,2] Error Map (FP/FN)
    [bottom] Metrics bar

Controls:
    Slice slider     — scroll through axial slices
    Threshold slider — adjust binarisation cutoff live
    Patient list     — switch between patients
"""

import json
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.widgets import RadioButtons, Slider

from config import META_FILE, METRICS_JSON, OUTPUT_DIR, TEST_DIR

plt.style.use("seaborn-v0_8-whitegrid")


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_patient(pid: str) -> dict:
    base  = os.path.join(OUTPUT_DIR, pid)
    flair = nib.load(os.path.join(base, "flair.nii.gz")).get_fdata().astype(np.float32)
    mean  = nib.load(os.path.join(base, "mean_prob.nii.gz")).get_fdata().astype(np.float32)
    var   = nib.load(os.path.join(base, "uncertainty.nii.gz")).get_fdata().astype(np.float32)

    gt = None
    pid_dir = os.path.join(TEST_DIR, pid)
    if os.path.isdir(pid_dir):
        for root, _, files in os.walk(pid_dir):
            for f in files:
                if "mask" in f.lower() and f.endswith(".nii.gz"):
                    gt = (nib.load(os.path.join(root, f)).get_fdata() > 0).astype(np.uint8)
                    break
            if gt is not None:
                break

    metrics = None
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON) as fh:
            report = json.load(fh)
        metrics = next((e for e in report.get("per_patient", []) if e.get("patient") == pid), None)

    return {"flair": flair, "mean_prob": mean, "uncertainty": var, "gt": gt, "metrics": metrics}


def load_threshold() -> float:
    if os.path.exists(META_FILE):
        with open(META_FILE) as fh:
            return float(json.load(fh).get("best_threshold", 0.5))
    return 0.5


def norm_vis(vol: np.ndarray) -> np.ndarray:
    lo, hi = vol.min(), vol.max()
    return (vol - lo) / (hi - lo + 1e-8)


# Error-map: 0 = correct (transparent), 1 = FP (red), 2 = FN (blue)
ERROR_CMAP = ListedColormap(np.array([
    [0,   0,   0,   0   ],
    [1,   0.2, 0.2, 0.85],
    [0.2, 0.4, 1,   0.85],
], dtype=np.float32))


def make_error_map(pred_bin: np.ndarray, gt) -> np.ndarray | None:
    if gt is None:
        return None
    err = np.zeros_like(pred_bin, dtype=np.uint8)
    err[(pred_bin == 1) & (gt == 0)] = 1   # FP
    err[(pred_bin == 0) & (gt == 1)] = 2   # FN
    return err


# ── Viewer ─────────────────────────────────────────────────────────────────────

class Viewer:

    def __init__(self, patients: list[str]):
        self.patients  = patients
        self.pid       = patients[0]
        self.threshold = load_threshold()
        self._load(self.pid)

        # ── Layout ────────────────────────────────────────────────────────────
        self.fig = plt.figure(figsize=(15, 9))
        self.fig.suptitle("", fontsize=11, fontweight="bold")

        gs = self.fig.add_gridspec(
            3, 3,
            left=0.18, right=0.97,
            top=0.92, bottom=0.16,
            hspace=0.25, wspace=0.06,
            height_ratios=[1, 1, 0.22],
        )

        self.axes      = [[self.fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]
        self.ax_info   = self.fig.add_subplot(gs[2, :])
        self.ax_info.axis("off")

        titles = [
            ["FLAIR",        "Lesion Probability",  "Binary Prediction"],
            ["Ground Truth", "Uncertainty",          "Error Map"],
        ]
        for r in range(2):
            for c in range(3):
                self.axes[r][c].set_title(titles[r][c], fontsize=9, pad=3)
                self.axes[r][c].axis("off")

        # ── Images ────────────────────────────────────────────────────────────
        z = self.z
        self.im_flair = self.axes[0][0].imshow(self.flair[:, :, z],    cmap="gray", origin="lower")
        self.im_prob  = self.axes[0][1].imshow(self.mean[:, :, z],     cmap="inferno", origin="lower", vmin=0, vmax=1)
        self.im_pred  = self.axes[0][2].imshow(self.pred_bin[:, :, z], cmap="gray", origin="lower", vmin=0, vmax=1)

        gt_slc  = self.gt[:, :, z]  if self.gt  is not None else np.zeros((2, 2), dtype=np.uint8)
        err_slc = self.err[:, :, z] if self.err is not None else np.zeros((2, 2), dtype=np.uint8)

        self.im_gt  = self.axes[1][0].imshow(gt_slc,               cmap="gray",   origin="lower", vmin=0, vmax=1)
        self.im_unc = self.axes[1][1].imshow(self.var_norm[:, :, z], cmap="hot",  origin="lower", vmin=0, vmax=1)
        self.im_err = self.axes[1][2].imshow(err_slc,              cmap=ERROR_CMAP, origin="lower", vmin=0, vmax=2)

        if self.gt  is None: self.axes[1][0].set_title("Ground Truth (N/A)", fontsize=9, pad=3)
        if self.err is None: self.axes[1][2].set_title("Error Map (N/A)",    fontsize=9, pad=3)

        self.fig.colorbar(self.im_prob, ax=self.axes[0][1], fraction=0.04, pad=0.03)
        self.fig.colorbar(self.im_unc,  ax=self.axes[1][1], fraction=0.04, pad=0.03)

        if self.err is not None:
            self.axes[1][2].legend(
                handles=[Patch(color="#ff3333", label="False Positive"),
                         Patch(color="#3366ff", label="False Negative")],
                loc="lower right", fontsize=7, framealpha=0.5,
            )

        # ── Controls ──────────────────────────────────────────────────────────
        ax_sl  = self.fig.add_axes([0.28, 0.10, 0.65, 0.022])
        ax_thr = self.fig.add_axes([0.28, 0.06, 0.65, 0.022])

        self.sl_slice = Slider(ax_sl,  "Slice",     0, self.flair.shape[2] - 1, valinit=z, valstep=1)
        self.sl_thr   = Slider(ax_thr, "Threshold", 0.01, 0.99, valinit=self.threshold, valstep=0.01)
        self.sl_thr.poly.set_facecolor("#E05A5A")

        self.sl_slice.on_changed(self._on_slice)
        self.sl_thr.on_changed(self._on_threshold)

        ax_radio = self.fig.add_axes([0.01, 0.18, 0.15, 0.72])
        ax_radio.set_title("Patients", fontsize=9)
        self.radio = RadioButtons(ax_radio, self.patients, activecolor="#4C72B0")
        for lbl in self.radio.labels:
            lbl.set_fontsize(8)
        self.radio.on_clicked(self._on_patient)

        # ── First draw ────────────────────────────────────────────────────────
        self._refresh_title()
        self._refresh_info()
        plt.show()

    # ── Data ──────────────────────────────────────────────────────────────────

    def _load(self, pid: str) -> None:
        d             = load_patient(pid)
        self.flair    = d["flair"]
        self.mean     = d["mean_prob"]
        self.var      = d["uncertainty"]
        self.gt       = d["gt"]
        self.metrics  = d["metrics"]
        self.var_norm = norm_vis(self.var)
        self.pred_bin = (self.mean >= self.threshold).astype(np.uint8)
        self.err      = make_error_map(self.pred_bin, self.gt)
        self.z        = self.flair.shape[2] // 2

    def _rebin(self) -> None:
        self.pred_bin = (self.mean >= self.threshold).astype(np.uint8)
        self.err      = make_error_map(self.pred_bin, self.gt)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_slice(self, val: float) -> None:
        self.z = int(val); self._refresh()

    def _on_threshold(self, val: float) -> None:
        self.threshold = float(val)
        self._rebin(); self._refresh(); self._refresh_info()

    def _on_patient(self, label: str) -> None:
        self.pid = label
        self._load(label)
        self.sl_slice.valmax = self.flair.shape[2] - 1
        self.sl_slice.set_val(self.z)
        self._refresh(); self._refresh_info()

    # ── Render ────────────────────────────────────────────────────────────────

    def _refresh(self) -> None:
        z = self.z
        self.im_flair.set_data(self.flair[:, :, z])
        self.im_prob.set_data( self.mean[:, :, z])
        self.im_pred.set_data( self.pred_bin[:, :, z])
        self.im_unc.set_data(  self.var_norm[:, :, z])
        if self.gt  is not None: self.im_gt.set_data( self.gt[:, :, z])
        if self.err is not None: self.im_err.set_data(self.err[:, :, z])
        self._refresh_title()
        self.fig.canvas.draw_idle()

    def _refresh_title(self) -> None:
        self.fig.suptitle(
            f"MS Lesion Segmentation  —  {self.pid}  |  threshold {self.threshold:.2f}",
            fontsize=11, fontweight="bold",
        )

    def _refresh_info(self) -> None:
        ax = self.ax_info
        ax.cla(); ax.axis("off")

        m = self.metrics
        if m:
            text = (
                f"Dice {m.get('dice','—')}   "
                f"AUROC {m.get('auroc','—')}   "
                f"Lesion F1 {m.get('f1','—')}   "
                f"Precision {m.get('precision','—')}   "
                f"Recall {m.get('recall','—')}   "
                f"TP {m.get('tp','—')}  FP {m.get('fp','—')}  FN {m.get('fn','—')}"
            )
        else:
            text = "No metrics found — run evaluate.py first."

        n_pred = int(self.pred_bin.sum())
        n_gt   = int(self.gt.sum()) if self.gt is not None else None
        vox_text = (
            f"Predicted voxels: {n_pred:,}"
            + (f"   GT voxels: {n_gt:,}" if n_gt is not None else "")
        )

        ax.text(0.5, 0.75, text,     transform=ax.transAxes, ha="center", va="center", fontsize=8.5)
        ax.text(0.5, 0.20, vox_text, transform=ax.transAxes, ha="center", va="center", fontsize=8, alpha=0.7)
        self.fig.canvas.draw_idle()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    patients = sorted(p for p in os.listdir(OUTPUT_DIR) if os.path.isdir(os.path.join(OUTPUT_DIR, p)))
    if not patients:
        raise FileNotFoundError(f"No patient folders in '{OUTPUT_DIR}'. Run inference.py first.")
    Viewer(patients)

