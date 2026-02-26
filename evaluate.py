"""
evaluate.py — compute segmentation metrics on the held-out test set.

Run AFTER inference.py has populated outputs/<patient_id>/.

Usage:
    python evaluate.py

Outputs:
    outputs/metrics_report.json   — per-patient + aggregate metrics
    outputs/metrics_summary.png   — bar chart of aggregate metrics

Metrics computed:
    Voxel-level:
        • Dice score          — standard overlap metric for segmentation papers
        • AUROC               — threshold-independent ranking quality

    Lesion-level (connected-component analysis):
        • Precision           — of lesions the model detected, how many are real
        • Recall              — of real lesions, how many did the model detect
        • F1                  — harmonic mean of precision and recall

Why lesion-level matters:
    A model can achieve high voxel Dice by finding most voxels of large lesions
    while completely missing small ones. Lesion-level F1 catches this — it
    treats each connected lesion region as a single detection, so missing a
    small lesion counts as a false negative regardless of its size.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score

from config import (
    META_FILE, METRICS_JSON, METRICS_PNG, MIN_LESION_VOXELS,
    OUTPUT_DIR, SEG_THRESHOLD, TEST_DIR,
)


# ── Voxel-level metrics ────────────────────────────────────────────────────────

def dice_score(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """
    Voxel-level Dice score.

    Args:
        pred_bin: Binary prediction volume (0/1), any shape.
        gt_bin:   Binary ground-truth volume, same shape.

    Returns:
        Dice score in [0, 1]. Returns 0.0 if both volumes are empty.
    """
    inter = (pred_bin * gt_bin).sum()
    denom = pred_bin.sum() + gt_bin.sum()
    if denom == 0:
        return 1.0   # both empty → perfect agreement
    return float(2 * inter / denom)


def auroc(prob_map: np.ndarray, gt_bin: np.ndarray) -> float:
    """
    Area under the ROC curve at voxel level.

    Flattens both volumes and computes AUROC across all voxels. Only
    meaningful when both classes are present — returns NaN otherwise.

    Args:
        prob_map: Continuous probability map in [0, 1], any shape.
        gt_bin:   Binary ground-truth, same shape.

    Returns:
        AUROC in [0, 1], or float('nan') if only one class present.
    """
    gt_flat   = gt_bin.flatten().astype(int)
    prob_flat = prob_map.flatten()

    if gt_flat.sum() == 0 or gt_flat.sum() == len(gt_flat):
        return float("nan")   # sklearn raises if only one class present

    return float(roc_auc_score(gt_flat, prob_flat))


# ── Lesion-level metrics ───────────────────────────────────────────────────────

def get_lesion_components(
    binary_vol: np.ndarray,
    min_voxels: int = MIN_LESION_VOXELS,
) -> tuple[np.ndarray, int]:
    """
    Label connected components in a binary volume, filtering small ones.

    Args:
        binary_vol: Binary 3-D volume.
        min_voxels: Components with fewer voxels than this are discarded.
                    Helps ignore single-voxel noise in predictions.

    Returns:
        (labelled_volume, n_components) where labelled_volume has integer
        labels 1..n_components and 0 for background.
    """
    labelled, n = cc_label(binary_vol)

    # Filter tiny components
    for comp_id in range(1, n + 1):
        if (labelled == comp_id).sum() < min_voxels:
            labelled[labelled == comp_id] = 0

    # Re-label after filtering to keep labels contiguous
    labelled, n = cc_label(labelled > 0)
    return labelled, n


def lesion_f1(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    iou_threshold: float = 0.1,
) -> dict[str, float]:
    """
    Lesion-level precision, recall, and F1 via connected-component matching.

    A predicted lesion is a true positive if its IoU with any ground-truth
    lesion exceeds iou_threshold. Each GT lesion can only be matched once.

    A low iou_threshold (0.1) is standard for MS lesion benchmarks because
    lesions are small — requiring high overlap would penalise correct
    detections that are slightly mis-sized.

    Args:
        pred_bin:      Binary prediction volume.
        gt_bin:        Binary ground-truth volume.
        iou_threshold: Minimum IoU to count as a true positive (default 0.1).

    Returns:
        Dict with keys: precision, recall, f1, tp, fp, fn.
    """
    pred_lab, n_pred = get_lesion_components(pred_bin)
    gt_lab,   n_gt   = get_lesion_components(gt_bin)

    matched_gt = set()
    tp = 0

    for pred_id in range(1, n_pred + 1):
        pred_mask = pred_lab == pred_id
        best_iou  = 0.0
        best_gt   = -1

        for gt_id in range(1, n_gt + 1):
            if gt_id in matched_gt:
                continue
            gt_mask = gt_lab == gt_id
            inter   = (pred_mask & gt_mask).sum()
            union   = (pred_mask | gt_mask).sum()
            iou     = inter / (union + 1e-8)
            if iou > best_iou:
                best_iou = iou
                best_gt  = gt_id

        if best_iou >= iou_threshold and best_gt != -1:
            tp += 1
            matched_gt.add(best_gt)

    fp = n_pred - tp
    fn = n_gt - tp

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        "precision": round(float(precision), 4),
        "recall":    round(float(recall),    4),
        "f1":        round(float(f1),        4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_pred_lesions": int(n_pred),
        "n_gt_lesions":   int(n_gt),
    }


# ── Per-patient evaluation ─────────────────────────────────────────────────────

def evaluate_patient(pid: str) -> dict | None:
    """
    Load inference outputs + ground-truth mask and compute all metrics.

    Expects:
        outputs/<pid>/mean_prob.nii.gz    — from inference.py
        test/<pid>/*mask*.nii.gz          — ground-truth

    Returns:
        Dict of metrics, or None if files are missing.
    """
    out_dir   = os.path.join(OUTPUT_DIR, pid)
    prob_path = os.path.join(out_dir, "mean_prob.nii.gz")

    if not os.path.exists(prob_path):
        print(f"  ⚠ Skipping {pid} — mean_prob.nii.gz not found")
        return None

    # Find ground-truth mask in TEST_DIR
    mask_path = None
    for root, _, files in os.walk(os.path.join(TEST_DIR, pid)):
        for f in files:
            if f.lower().endswith(".nii.gz") and "mask" in f.lower():
                mask_path = os.path.join(root, f)
                break

    if mask_path is None:
        print(f"  ⚠ Skipping {pid} — ground-truth mask not found in {TEST_DIR}")
        return None

    prob_map = nib.load(prob_path).get_fdata().astype(np.float32)
    gt_bin   = (nib.load(mask_path).get_fdata() > 0).astype(np.uint8)

    # Load tuned threshold from meta.json if available, else fall back to config default
    threshold = SEG_THRESHOLD
    if os.path.exists(META_FILE):
        with open(META_FILE) as f:
            meta = json.load(f)
        threshold = meta.get("best_threshold", SEG_THRESHOLD)

    pred_bin = (prob_map >= threshold).astype(np.uint8)

    metrics = {
        "patient":   pid,
        "threshold": round(float(threshold), 4),
        "dice":      round(dice_score(pred_bin, gt_bin), 4),
        "auroc":     round(auroc(prob_map, gt_bin), 4),
        **lesion_f1(pred_bin, gt_bin),
    }

    print(
        f"  {pid:20s} | "
        f"Dice: {metrics['dice']:.3f} | "
        f"AUROC: {metrics['auroc']:.3f} | "
        f"Lesion F1: {metrics['f1']:.3f} "
        f"(TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']})"
    )
    return metrics


# ── Aggregate + save ───────────────────────────────────────────────────────────

def aggregate(results: list[dict]) -> dict:
    """Compute mean ± std across patients for each scalar metric."""
    keys = ["dice", "auroc", "precision", "recall", "f1"]
    agg  = {}
    for k in keys:
        vals = [r[k] for r in results if not np.isnan(r.get(k, float("nan")))]
        agg[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std":  round(float(np.std(vals)),  4),
            "n":    len(vals),
        }
    return agg


def save_report(results: list[dict], agg: dict) -> None:
    report = {"aggregate": agg, "per_patient": results}
    with open(METRICS_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n📄 Report saved → {METRICS_JSON}")


def save_summary_plot(agg: dict) -> None:
    """Bar chart of mean metrics with ±1 std error bars."""
    labels = ["Dice", "AUROC", "Precision", "Recall", "Lesion F1"]
    keys   = ["dice", "auroc", "precision", "recall", "f1"]
    means  = [agg[k]["mean"] for k in keys]
    stds   = [agg[k]["std"]  for k in keys]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=6,
                  color=["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"],
                  alpha=0.85, edgecolor="white")

    # Annotate bar tops with mean value
    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{mean:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Segmentation metrics on test set (mean ± std)")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(METRICS_PNG, dpi=150)
    plt.close(fig)
    print(f"📊 Summary plot saved → {METRICS_PNG}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    patients = sorted(os.listdir(OUTPUT_DIR))

    if not patients:
        raise FileNotFoundError(
            f"No patient folders in '{OUTPUT_DIR}'. Run inference.py first."
        )

    print(f"Evaluating {len(patients)} patients...\n")
    results = [r for pid in patients if (r := evaluate_patient(pid)) is not None]

    if not results:
        raise RuntimeError("No patients could be evaluated — check file paths.")

    agg = aggregate(results)

    print("\n── Aggregate results ─────────────────────────────────────────────")
    for k, v in agg.items():
        print(f"  {k:12s}: {v['mean']:.4f} ± {v['std']:.4f}  (n={v['n']})")

    save_report(results, agg)
    save_summary_plot(agg)
    print("\n✔ Evaluation complete.")
