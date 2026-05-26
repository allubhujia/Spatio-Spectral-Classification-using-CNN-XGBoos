"""
main.py
--------
TRAINING pipeline for the DeepBoost hybrid CNN-XGBoost satellite classifier.

This script:
    1. Stacks Sentinel-2 bands into a multi-band GeoTIFF
    2. Extracts labelled patches using spectral-index heuristics
    3. Trains the CNN feature extractor (with training curves)
    4. Trains XGBoost on the extracted CNN features
    5. Evaluates on the validation set (confusion matrix, report)
    6. Saves all trained model weights for later inference

After training, use  predict.py  to classify an unseen satellite image.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from notebooks.preprocessing import stack_bands, extract_patches
from models.cnn_model import build_cnn, extract_features
from models.xgboost_model import train_xgboost, evaluate_model


BASE_DIR        = os.path.dirname(os.path.abspath(__file__))

DATA_DIR        = os.path.join(BASE_DIR,  "data")
RAW_DIR         = os.path.join(DATA_DIR,  "raw",       "sentinel_scene_1")
PROCESSED_DIR   = os.path.join(DATA_DIR,  "processed")
PATCHES_DIR     = os.path.join(PROCESSED_DIR, "patches")
FEATURES_DIR    = os.path.join(DATA_DIR,  "features")

MODELS_DIR      = os.path.join(BASE_DIR,  "models")
PLOT_LOSS_DIR   = os.path.join(BASE_DIR,  "plot_loss")
NOTEBOOKS_DIR   = os.path.join(BASE_DIR,  "notebooks")

STACKED_PATH    = os.path.join(PROCESSED_DIR, "stacked_image.tif")

CLASS_PREFIX    = "class_"
CLASSES         = ["vegetation", "water", "urban", "bare"]

BAND_FILES      = [
    os.path.join(RAW_DIR, "B02.jp2"),
    os.path.join(RAW_DIR, "B03.jp2"),
    os.path.join(RAW_DIR, "B04.jp2"),
    os.path.join(RAW_DIR, "B08.jp2"),
    os.path.join(RAW_DIR, "B11.jp2"),
]


def create_directory_structure():
    dirs = [
        RAW_DIR, PROCESSED_DIR, FEATURES_DIR,
        MODELS_DIR, PLOT_LOSS_DIR, NOTEBOOKS_DIR,
    ] + [os.path.join(PATCHES_DIR, CLASS_PREFIX + cls) for cls in CLASSES]

    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"[DIR] {os.path.relpath(d, BASE_DIR)}")
    print("[INFO] Directory structure ready.\n")


def plot_training_curves(history, outputs_dir):
    """Save loss curves for training vs. validation."""
    if history is None:
        print("  [WARN] No training history to plot (pretrain was skipped).")
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # --- Loss ---
    ax1.plot(history.history["loss"],     label="Train Loss",     linewidth=2)
    ax1.plot(history.history["val_loss"], label="Val Loss", linewidth=2, linestyle="--")
    ax1.set_title("Loss Over Epochs", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (Sparse Categorical Crossentropy)")
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(outputs_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved training curves → {path}")


def main():
    print("=" * 60)
    print("   DeepBoost  –  TRAINING Pipeline")
    print("=" * 60)

    # ── STEP 0: Directories ──────────────────────────────────────
    print("\n[STEP 0] Setting up directories ...")
    create_directory_structure()

    # ── STEP 1: Band stacking ────────────────────────────────────
    print("[STEP 1] Stacking bands ...")
    if os.path.exists(STACKED_PATH):
        print(f"  Stacked image already exists: {STACKED_PATH}")
    else:
        for bf in BAND_FILES:
            if not os.path.exists(bf):
                print(f"  [WARN] Band file missing: {bf}")
                print("  Place B02–B11 files in data/raw/sentinel_scene_1/ and re-run.")
                sys.exit(1)
        stack_bands(BAND_FILES, STACKED_PATH)

    # ── STEP 2: Patch extraction ─────────────────────────────────
    print("\n[STEP 2] Extracting labelled patches ...")
    extract_patches(
        stacked_path=STACKED_PATH,
        patches_dir=PATCHES_DIR,
        classes=CLASSES,
        class_prefix=CLASS_PREFIX,
        patch_size=64,
    )

    # ── STEP 3: CNN training + feature extraction ────────────────
    print("\n[STEP 3] Training CNN + extracting features ...")
    cnn = build_cnn(input_shape=(64, 64, 5))

    train_feat, train_labels, test_feat, test_labels, history = extract_features(
        cnn=cnn,
        patches_dir=PATCHES_DIR,
        classes=CLASSES,
        class_prefix=CLASS_PREFIX,
        features_dir=FEATURES_DIR,
        models_dir=MODELS_DIR,
        patch_size=64,
        bands=5,
    )
    print(f"  Train features : {train_feat.shape}")
    print(f"  Test  features : {test_feat.shape}")

    # ── STEP 4: Plot training curves ─────────────────────────────
    print("\n[STEP 4] Plotting training curves ...")
    plot_training_curves(history, PLOT_LOSS_DIR)

    # ── STEP 5: Train XGBoost ─────────────────────────
    print("\n[STEP 5] Training XGBoost classifier ...")
    xgb = train_xgboost(
        train_features=train_feat,
        train_labels=train_labels,
        models_dir=MODELS_DIR,
    )

    # ── Done ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("   TRAINING COMPLETE!")
    print("   Saved models  → models/saved_weights.h5, models/xgboost_classifier.pkl")
    print("   Saved results → plot_loss/")
    print("")
    print("   To classify an unseen image, run:")
    print("     python predict.py --bands B02.jp2 B03.jp2 B04.jp2 B08.jp2 B11.jp2")
    print("=" * 60)


if __name__ == "__main__":
    main()