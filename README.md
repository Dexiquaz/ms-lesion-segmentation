# MS Lesion Segmentation with Uncertainty Estimation

Patch-based 3-D U-Net for automated multiple sclerosis (MS) white matter lesion segmentation from longitudinal FLAIR MRI, with Monte Carlo Dropout uncertainty estimation.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Dataset](#dataset)
- [Configuring `config.py`](#configuring-configpy)
- [Pipeline](#pipeline)
- [Key Hyperparameters](#key-hyperparameters)
- [What to Commit / Not Commit](#what-to-commit--not-commit)
- [Notes](#notes)

---

## Project Structure

```
ms-lesion-segmentation/
│
├── README.md
├── requirements.txt
├── .gitignore
├── config.py             ← all paths and hyperparameters live here
│
├── train.py              ← step 1: train the model
├── tune_threshold.py     ← step 2: find optimal binarisation threshold
├── inference.py          ← step 3: run MC-Dropout inference on test set
├── evaluate.py           ← step 4: compute segmentation metrics
├── calibration.py        ← step 5: uncertainty & calibration analysis
├── visualize.py          ← interactive slice viewer
│
└── utils/
    ├── __init__.py
    ├── volume_ops.py     ← normalize, extract_patches, reconstruct_volume
    ├── dataset.py        ← MSLongitudinalDataset (PyTorch Dataset)
    ├── model.py          ← UNet3D with MC-Dropout architecture
    └── losses.py         ← combined Dice + BCE loss
```

---

## Requirements

- Python 3.9+
- CUDA-capable GPU recommended (falls back to CPU automatically)

```
torch>=2.0
nibabel>=5.0
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
tqdm>=4.65
scikit-learn>=1.3
```

---

## Setup

```bash
git clone https://github.com/<your-username>/ms-lesion-segmentation.git
cd ms-lesion-segmentation
pip install -r requirements.txt
```

---

## Dataset

This project uses the **MSLesSeg dataset** — a longitudinal MS lesion segmentation dataset with FLAIR MRI volumes and expert lesion masks.

**Download:** [[MSLesSeg on Zenodo](https://zenodo.org/records/8376078)](https://springernature.figshare.com/articles/dataset/MSLesSeg_baseline_and_benchmarking_of_a_new_Multiple_Sclerosis_Lesion_Segmentation_dataset/27919209)  

After downloading and extracting, the dataset should be organised as follows:

```
<your_data_root>/
├── train/
│   ├── P01/
│   │   ├── session1/
│   │   │   ├── *flair*.nii.gz
│   │   │   └── *mask*.nii.gz
│   │   └── session2/
│   │       ├── *flair*.nii.gz
│   │       └── *mask*.nii.gz
│   └── P02/
│       └── ...
└── test/
    ├── P54/
    │   └── ...
    └── ...
```

The code searches recursively for any file matching `*flair*.nii.gz` (input) and `*mask*.nii.gz` (ground truth label) within each patient folder.

> **Important:** Never commit NIfTI files. Patient imaging data is excluded by `.gitignore` (`*.nii`, `*.nii.gz`).

---

## Configuring `config.py`

`config.py` is the single place to change before running anything. Open it and update the following:

### Paths (must change)

```python
DATA_ROOT = r"D:\ANN_Project\27919209\MSLesSeg Dataset"  # ← change this to where you extracted the dataset
```

`TRAIN_DIR` and `TEST_DIR` are derived from `DATA_ROOT` automatically — you don't need to touch them.

### Training settings (optional)

| Variable | Default | When to change |
|---|---|---|
| `PATCH_SIZE` | `(168, 168, 168)` | Lower (e.g. `(128,128,128)`) if you're running out of VRAM |
| `PATCH_STRIDE` | `(21, 21, 21)` | Lower stride = more patches = slower but more coverage |
| `EPOCHS` | `101` | Increase for longer training runs |
| `BATCHSIZE` | `1` | Increase to `2` or `4` if your GPU has ≥16 GB VRAM |
| `LR` | `1e-4` | Standard starting point; lower to `5e-5` if loss is unstable |
| `PATIENCE` | `10` | Early stopping — increase if you want to train longer |
| `VAL_SPLIT` | `0.15` | Fraction of training patients held out for validation |
| `SEED` | `42` | Change to get a different train/val split |

### Inference settings (optional)

| Variable | Default | When to change |
|---|---|---|
| `MC_RUNS` | `8` | More runs = better uncertainty estimate but slower inference |
| `SEG_THRESHOLD` | `0.5` | Overwritten automatically after running `tune_threshold.py` |
| `MIN_LESION_VOXELS` | `3` | Minimum voxel count for a connected component to count as a lesion |

> After changing `DATA_ROOT`, no other edits are needed to get the full pipeline running.

---

## Pipeline

Run the scripts in this order:

### Step 1 — Train
```bash
python train.py
```
- Holds out `VAL_SPLIT` fraction of patients for validation (patient-level, reproducible via `SEED`).
- Saves the best checkpoint to `checkpoints/best_model.pth`.
- Saves training curves to `checkpoints/training_curves.png`.
- Re-running skips training if the checkpoint already exists. Delete `checkpoints/` to force a full retrain.

### Step 2 — Tune threshold
```bash
python tune_threshold.py
```
- Sweeps binarisation thresholds from `THRESHOLD_SWEEP_MIN` to `THRESHOLD_SWEEP_MAX`.
- Selects the threshold maximising mean Dice on the validation set.
- Saves the best threshold to `checkpoints/meta.json` — picked up automatically by `evaluate.py`.

### Step 3 — Inference
```bash
python inference.py
```
- Runs MC-Dropout inference (`MC_RUNS` forward passes per patch) on every scan in `TEST_DIR`.
- Outputs three NIfTI volumes per patient to `outputs/<patient_id>/`:

| File | Contents |
|---|---|
| `flair.nii.gz` | Normalised input FLAIR |
| `mean_prob.nii.gz` | Mean lesion probability map |
| `uncertainty.nii.gz` | Voxel-wise variance (epistemic uncertainty) |

### Step 4 — Evaluate
```bash
python evaluate.py
```
- Computes voxel-level and lesion-level metrics against ground truth masks.
- Saves `outputs/metrics_report.json` and `outputs/metrics_summary.png`.

Metrics computed:

| Metric | Level | Description |
|---|---|---|
| Dice score | Voxel | Standard overlap metric |
| AUROC | Voxel | Threshold-independent ranking quality |
| Precision | Lesion | Of detected lesions, how many are real |
| Recall | Lesion | Of real lesions, how many were detected |

### Step 5 — Calibration (optional)
```bash
python calibration.py
```
- Generates a reliability diagram and ECE (Expected Calibration Error).
- Plots uncertainty-vs-error correlation.
- Saves results to `outputs/calibration_report.json`.

### Visualise (any time after inference)
```bash
python visualize.py
```
Opens an interactive matplotlib window with:
- FLAIR / lesion probability / uncertainty panels side by side
- An overlay combining all three
- A slice slider and a patient selector

---

## Key Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `PATCH_SIZE` | `(168, 168, 168)` | 3-D patch size extracted from each volume |
| `PATCH_STRIDE` | `(21, 21, 21)` | Stride between patches (overlapping) |
| `EPOCHS` | `101` | Maximum training epochs |
| `BATCHSIZE` | `1` | Batch size per gradient update |
| `LR` | `1e-4` | Adam learning rate |
| `PATIENCE` | `10` | Early stopping patience (validation loss) |
| `MC_RUNS` | `8` | MC-Dropout forward passes for uncertainty estimation |
| `SEG_THRESHOLD` | `0.5` | Probability cutoff for binary lesion mask |
| `MIN_LESION_VOXELS` | `3` | Minimum connected-component size |

---

## What to Commit / Not Commit

| Commit ✅ | Do NOT commit ❌ |
|---|---|
| All `.py` source files | `checkpoints/*.pth` (model weights, large binary) |
| `requirements.txt` | `outputs/` (generated from your local data) |
| `README.md`, `.gitignore` | `*.nii`, `*.nii.gz` (patient imaging data) |
| `utils/` folder | `__pycache__/`, `.pyc` files |
| `checkpoints/.gitkeep` | Your local `DATA_ROOT` path (it's in `config.py`, not tracked) |

The provided `.gitignore` handles all exclusions automatically. The `checkpoints/` and `outputs/` folders are excluded but their `.gitkeep` files keep the directory structure in the repo so the code runs without needing to create them manually.

---

## Notes

- **GPU:** Detected automatically via `torch.cuda.is_available()`. No config change needed.
- **Retraining detection:** Only checks whether `EPOCHS` changed. If you modify the architecture, data, or loss function, delete `checkpoints/` to force a full retrain.
- **MC-Dropout:** The model uses `Dropout3d(0.3)` in the bottleneck. During inference, dropout layers stay active while the rest of the network runs in eval mode — this is what produces the uncertainty estimates.
- **Loss function:** Combined Dice + BCE with a `pos_weight` computed from the training masks to handle severe class imbalance (lesions are a small fraction of total brain volume).
