"""
calibration.py — uncertainty validation and probability calibration analysis.

Run AFTER inference.py has populated outputs/<patient_id>/ with:
    mean_prob.nii.gz     — mean predicted probability (MC-Dropout mean)
    uncertainty.nii.gz   — voxel-wise variance       (MC-Dropout variance)

Usage:
    python calibration.py

Outputs:
    outputs/reliability_diagram.png         — calibration curve vs perfect diagonal
    outputs/uncertainty_error_correlation.png — variance vs prediction error plot
    outputs/calibration_report.json         — ECE + correlation statistics

Why each analysis matters:
─────────────────────────────────────────────────────────────────────────────
Reliability diagram + ECE:
    A model is well-calibrated if, among all voxels it predicts with
    probability p, roughly fraction p of them are actually lesion.
    The reliability diagram plots this — perfect calibration is the diagonal.
    ECE (Expected Calibration Error) summarises the gap as a single number.
    Reporting ECE in a paper shows reviewers you care about trustworthiness,
    not just peak Dice.

Uncertainty-error correlation:
    MC-Dropout uncertainty (variance across forward passes) is only useful
    if it predicts where the model is wrong. This plot bins voxels by
    uncertainty level and shows what fraction of voxels in each bin are
    misclassified. A good uncertainty estimator shows a monotone increasing
    curve — the model knows what it doesn't know.
    This is the core empirical validation of the MC-Dropout contribution.
─────────────────────────────────────────────────────────────────────────────
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.stats import spearmanr

from config import (
    CALIBRATION_BINS, CALIBRATION_JSON, OUTPUT_DIR,
    RELIABILITY_PNG, SEG_THRESHOLD, TEST_DIR,
    UNCERTAINTY_CORR_PNG, META_FILE,
)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_patient_outputs(pid: str) -> dict | None:
    """
    Load inference outputs and ground-truth mask for one patient.

    Returns dict with keys: prob_map, uncertainty, gt_bin, pred_bin, errors
    or None if any file is missing.
    """
    out_dir      = os.path.join(OUTPUT_DIR, pid)
    prob_path    = os.path.join(out_dir, "mean_prob.nii.gz")
    unc_path     = os.path.join(out_dir, "uncertainty.nii.gz")

    if not os.path.exists(prob_path) or not os.path.exists(unc_path):
        print(f"  ⚠ Skipping {pid} — inference outputs missing")
        return None

    # Find ground-truth mask
    mask_path = None
    for root, _, files in os.walk(os.path.join(TEST_DIR, pid)):
        for f in files:
            if f.lower().endswith(".nii.gz") and "mask" in f.lower():
                mask_path = os.path.join(root, f)
                break

    if mask_path is None:
        print(f"  ⚠ Skipping {pid} — ground-truth mask not found")
        return None

    # Load tuned threshold if available
    threshold = SEG_THRESHOLD
    if os.path.exists(META_FILE):
        with open(META_FILE) as f:
            meta = json.load(f)
        threshold = meta.get("best_threshold", SEG_THRESHOLD)

    prob_map    = nib.load(prob_path).get_fdata().astype(np.float32)
    uncertainty = nib.load(unc_path).get_fdata().astype(np.float32)
    gt_bin      = (nib.load(mask_path).get_fdata() > 0).astype(np.uint8)
    pred_bin    = (prob_map >= threshold).astype(np.uint8)

    # Error map: 1 where prediction disagrees with ground truth
    errors = (pred_bin != gt_bin).astype(np.uint8)

    return {
        "prob_map":    prob_map.flatten(),
        "uncertainty": uncertainty.flatten(),
        "gt_bin":      gt_bin.flatten(),
        "errors":      errors.flatten(),
    }


# ── Reliability diagram + ECE ──────────────────────────────────────────────────

def compute_calibration(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> dict:
    """
    Compute reliability diagram data and Expected Calibration Error (ECE).

    Voxels are grouped into n_bins equal-width probability bins. For each
    bin we compute:
        - mean predicted probability (confidence)
        - fraction of voxels that are actually lesion (accuracy/frequency)
        - number of voxels in the bin (for weighting ECE)

    ECE is the weighted average of |confidence - frequency| across bins,
    weighted by bin size so large bins contribute more.

    Args:
        probs:  Flat array of predicted probabilities in [0, 1].
        labels: Flat array of binary ground-truth labels.
        n_bins: Number of equal-width bins.

    Returns:
        Dict with bin_centers, bin_freqs, bin_confs, bin_counts, ece.
    """
    bin_edges  = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs  = []   # mean predicted probability per bin
    bin_freqs  = []   # fraction of positives per bin
    bin_counts = []   # number of voxels per bin

    for i in range(n_bins):
        lo, hi  = bin_edges[i], bin_edges[i + 1]
        in_bin  = (probs >= lo) & (probs < hi)
        count   = int(in_bin.sum())

        if count == 0:
            bin_confs.append((lo + hi) / 2)
            bin_freqs.append(0.0)
            bin_counts.append(0)
        else:
            bin_confs.append(float(probs[in_bin].mean()))
            bin_freqs.append(float(labels[in_bin].mean()))
            bin_counts.append(count)

    bin_confs  = np.array(bin_confs)
    bin_freqs  = np.array(bin_freqs)
    bin_counts = np.array(bin_counts)
    total      = bin_counts.sum()

    ece = float(
        np.sum(bin_counts * np.abs(bin_confs - bin_freqs)) / (total + 1e-8)
    )

    return {
        "bin_centers": ((bin_edges[:-1] + bin_edges[1:]) / 2).tolist(),
        "bin_confs":   bin_confs.tolist(),
        "bin_freqs":   bin_freqs.tolist(),
        "bin_counts":  bin_counts.tolist(),
        "ece":         round(ece, 6),
    }


def save_reliability_diagram(cal: dict) -> None:
    """
    Plot reliability diagram with calibration gap shading.

    The gap between the bars and the diagonal visually shows over/under
    confidence. A model that always predicts low probabilities (common with
    class imbalance) will appear clustered in the left bins.
    """
    centers = np.array(cal["bin_centers"])
    confs   = np.array(cal["bin_confs"])
    freqs   = np.array(cal["bin_freqs"])
    counts  = np.array(cal["bin_counts"])
    ece     = cal["ece"]

    fig, ax = plt.subplots(figsize=(7, 7))

    # Perfect calibration diagonal
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")

    # Gap shading (where model is miscalibrated)
    ax.bar(
        centers, freqs,
        width=1.0 / CALIBRATION_BINS,
        alpha=0.5, color="#4C72B0", edgecolor="white",
        label="Model (fraction of positives)",
    )

    # Confidence line
    mask = counts > 0
    ax.plot(confs[mask], freqs[mask], "o-", color="#C44E52",
            linewidth=2, markersize=6, label="Bin mean confidence")

    ax.set_xlabel("Mean predicted probability", fontsize=12)
    ax.set_ylabel("Fraction of positives (actual lesion frequency)", fontsize=12)
    ax.set_title(f"Reliability Diagram  |  ECE = {ece:.4f}", fontsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(RELIABILITY_PNG, dpi=150)
    plt.close(fig)
    print(f"  📊 Reliability diagram saved → {RELIABILITY_PNG}")


# ── Uncertainty-error correlation ──────────────────────────────────────────────

def compute_uncertainty_correlation(
    uncertainty: np.ndarray,
    errors: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> dict:
    """
    Compute the correlation between voxel uncertainty and prediction error.

    Voxels are grouped into n_bins equal-width uncertainty bins. For each
    bin we compute the error rate (fraction of voxels that are misclassified).
    A good uncertainty estimator shows monotone increasing error rate.

    Also computes Spearman rank correlation between per-voxel uncertainty
    and error (binary), which gives a single scalar for the paper.

    Args:
        uncertainty: Flat array of MC-Dropout variance values.
        errors:      Flat binary array (1 = misclassified voxel).
        n_bins:      Number of bins for the plot.

    Returns:
        Dict with bin_centers, bin_error_rates, spearman_r, spearman_p.
    """
    # Subsample for speed if volume is huge (>5M voxels)
    if len(uncertainty) > 5_000_000:
        idx = np.random.default_rng(0).choice(len(uncertainty), 5_000_000, replace=False)
        uncertainty = uncertainty[idx]
        errors      = errors[idx]

    bin_edges      = np.linspace(uncertainty.min(), uncertainty.max(), n_bins + 1)
    bin_centers    = []
    bin_error_rates = []

    for i in range(n_bins):
        lo, hi  = bin_edges[i], bin_edges[i + 1]
        in_bin  = (uncertainty >= lo) & (uncertainty < hi)
        if in_bin.sum() == 0:
            bin_centers.append(float((lo + hi) / 2))
            bin_error_rates.append(0.0)
        else:
            bin_centers.append(float(uncertainty[in_bin].mean()))
            bin_error_rates.append(float(errors[in_bin].mean()))

    # Spearman correlation — non-parametric, robust to outliers
    rho, pval = spearmanr(uncertainty, errors)

    return {
        "bin_centers":      bin_centers,
        "bin_error_rates":  bin_error_rates,
        "spearman_r":       round(float(rho),  4),
        "spearman_p":       round(float(pval), 6),
    }


def save_uncertainty_correlation_plot(corr: dict) -> None:
    """
    Plot error rate per uncertainty bin with Spearman ρ annotation.

    A monotone increasing curve here means the model's uncertainty is
    meaningful — it fires highest where it's most likely to be wrong.
    """
    centers = corr["bin_centers"]
    rates   = corr["bin_error_rates"]
    rho     = corr["spearman_r"]
    pval    = corr["spearman_p"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(centers, rates, "o-", color="#55A868", linewidth=2,
            markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    ax.fill_between(centers, rates, alpha=0.15, color="#55A868")

    sig_str = f"p = {pval:.4f}" if pval >= 0.001 else "p < 0.001"
    ax.set_xlabel("MC-Dropout uncertainty (variance)", fontsize=12)
    ax.set_ylabel("Error rate (fraction misclassified)", fontsize=12)
    ax.set_title(
        f"Uncertainty–Error Correlation  |  Spearman ρ = {rho:.3f}, {sig_str}",
        fontsize=12,
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(UNCERTAINTY_CORR_PNG, dpi=150)
    plt.close(fig)
    print(f"  📊 Uncertainty-error plot saved → {UNCERTAINTY_CORR_PNG}")


# ── Aggregate across patients ──────────────────────────────────────────────────

def run_calibration_analysis(patient_data: list[dict]) -> dict:
    """
    Pool voxels across all patients and run both analyses.

    Pooling is correct here because calibration is a property of the model,
    not individual patients — we want enough voxels to fill all bins reliably.
    """
    print("\nPooling voxels across all patients...")
    all_probs  = np.concatenate([d["prob_map"]    for d in patient_data])
    all_labels = np.concatenate([d["gt_bin"]      for d in patient_data])
    all_unc    = np.concatenate([d["uncertainty"] for d in patient_data])
    all_errors = np.concatenate([d["errors"]      for d in patient_data])

    print(f"  Total voxels: {len(all_probs):,}")
    print(f"  Lesion voxels: {int(all_labels.sum()):,} "
          f"({100 * all_labels.mean():.2f}%)")

    print("\nComputing calibration...")
    cal  = compute_calibration(all_probs, all_labels)
    print(f"  ECE = {cal['ece']:.4f}  "
          f"({'well-calibrated' if cal['ece'] < 0.05 else 'consider calibration post-processing'})")

    print("\nComputing uncertainty-error correlation...")
    corr = compute_uncertainty_correlation(all_unc, all_errors)
    print(f"  Spearman ρ = {corr['spearman_r']:.3f}  (p = {corr['spearman_p']:.4f})")
    if corr["spearman_r"] > 0.3:
        print("  ✔ Uncertainty is meaningfully correlated with errors")
    else:
        print("  ⚠ Weak correlation — uncertainty may not be well-calibrated")

    return {"calibration": cal, "uncertainty_correlation": corr}


def save_report(report: dict) -> None:
    with open(CALIBRATION_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n📄 Calibration report saved → {CALIBRATION_JSON}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    patients = sorted(os.listdir(OUTPUT_DIR))

    if not patients:
        raise FileNotFoundError(
            f"No patient folders in '{OUTPUT_DIR}'. Run inference.py first."
        )

    print(f"Loading outputs for {len(patients)} patients...")
    patient_data = [
        d for pid in patients
        if (d := load_patient_outputs(pid)) is not None
    ]

    if not patient_data:
        raise RuntimeError(
            "No patient data could be loaded. "
            "Check that inference.py has been run and TEST_DIR is correct."
        )

    report = run_calibration_analysis(patient_data)

    save_reliability_diagram(report["calibration"])
    save_uncertainty_correlation_plot(report["uncertainty_correlation"])
    save_report(report)

    print("\n── Summary ───────────────────────────────────────────────────────")
    print(f"  ECE:        {report['calibration']['ece']:.4f}")
    print(f"  Spearman ρ: {report['uncertainty_correlation']['spearman_r']:.3f}")
    print("\n✔ Calibration analysis complete.")
