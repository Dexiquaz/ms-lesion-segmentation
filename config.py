import os
import torch

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_ROOT  = r"D:\ANN_Project\27919209\MSLesSeg Dataset"
TRAIN_DIR  = os.path.join(DATA_ROOT, "train")
TEST_DIR   = os.path.join(DATA_ROOT, "test")

CHECKPOINT_DIR = "checkpoints"
BEST_CKPT      = os.path.join(CHECKPOINT_DIR, "best_model.pth")
META_FILE      = os.path.join(CHECKPOINT_DIR, "meta.json")
OUTPUT_DIR     = "outputs"

# ── Patch settings ─────────────────────────────────────────────────────────────
PATCH_SIZE   = (168, 168, 168)
PATCH_STRIDE = (21, 21, 21)

# ── Training ───────────────────────────────────────────────────────────────────
EPOCHS    = 101
BATCHSIZE = 1
LR        = 1e-4

# ── Validation split ───────────────────────────────────────────────────────────
VAL_SPLIT = 0.15   # fraction of train/ scans held out for validation
SEED      = 42     # fixed seed — keeps the split identical across runs

# ── Early stopping ─────────────────────────────────────────────────────────────
PATIENCE  = 10
MIN_DELTA = 1e-4

# ── Outputs ────────────────────────────────────────────────────────────────────
CURVES_PATH = os.path.join(CHECKPOINT_DIR, "training_curves.png")

# ── Inference ──────────────────────────────────────────────────────────────────
MC_RUNS = 8

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Evaluation ─────────────────────────────────────────────────────────────────
METRICS_JSON = os.path.join(OUTPUT_DIR, "metrics_report.json")
METRICS_PNG  = os.path.join(OUTPUT_DIR, "metrics_summary.png")
SEG_THRESHOLD    = 0.5   # default binarisation threshold (tuned in Section 4)
MIN_LESION_VOXELS = 3    # connected components smaller than this are ignored

# ── Threshold tuning ───────────────────────────────────────────────────────────
THRESHOLD_SWEEP_MIN  = 0.1
THRESHOLD_SWEEP_MAX  = 0.9
THRESHOLD_SWEEP_STEP = 0.05   # 17 candidate thresholds
THRESHOLD_PLOT       = os.path.join(CHECKPOINT_DIR, "threshold_sweep.png")

# ── Calibration ────────────────────────────────────────────────────────────────
CALIBRATION_BINS    = 10    # number of bins for reliability diagram and ECE
CALIBRATION_JSON    = os.path.join(OUTPUT_DIR, "calibration_report.json")
RELIABILITY_PNG     = os.path.join(OUTPUT_DIR, "reliability_diagram.png")
UNCERTAINTY_CORR_PNG = os.path.join(OUTPUT_DIR, "uncertainty_error_correlation.png")
