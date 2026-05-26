"""
predict.py
-----------
INFERENCE script — classify an unseen satellite image using the trained
CNN + XGBoost models.

Usage:
    python predict.py --bands B02.jp2 B03.jp2 B04.jp2 B08.jp2 B11.jp2
    python predict.py --bands path/to/B02.jp2 path/to/B03.jp2 path/to/B04.jp2 path/to/B08.jp2 path/to/B11.jp2
    python predict.py --stacked path/to/already_stacked.tif

The script will:
    1. Stack the bands (or use a pre-stacked GeoTIFF)
    2. Load the saved CNN weights + XGBoost model
    3. Slide a window across the full image
    4. Generate a colour-coded classification map
"""
import os
import sys
import argparse
import numpy as np

from notebooks.preprocessing import stack_bands
from models.cnn_model import build_cnn
from models.xgboost_model import load_xgboost
from postprocessing import generate_classification_map


BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def main():
    parser = argparse.ArgumentParser(
        description="Classify an unseen satellite image using trained CNN + XGBoost.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--bands", nargs=5, metavar="FILE",
        help="5 band files in order: B02 B03 B04 B08 B11",
    )
    parser.add_argument(
        "--stacked", type=str, default=None,
        help="Path to an already-stacked multi-band GeoTIFF (skip band stacking).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=os.path.join(BASE_DIR, "outputs"),
        help="Directory to save the classification map (default: outputs/).",
    )
    parser.add_argument(
        "--patch-size", type=int, default=64,
        help="Sliding window size in pixels (default: 64).",
    )
    parser.add_argument(
        "--stride", type=int, default=None,
        help="Stride between windows (default: same as patch-size = no overlap).",
    )
    args = parser.parse_args()

    # ── Validate inputs ──────────────────────────────────────────
    if args.bands is None and args.stacked is None:
        parser.error("Provide either --bands (5 files) or --stacked (1 GeoTIFF).")

    print("=" * 60)
    print("   DeepBoost  –  PREDICTION on Unseen Image")
    print("=" * 60)

    # ── Step 1: Get stacked image ────────────────────────────────
    if args.stacked:
        stacked_path = args.stacked
        print(f"\n[STEP 1] Using pre-stacked image: {stacked_path}")
    else:
        print("\n[STEP 1] Stacking bands ...")
        for bf in args.bands:
            if not os.path.exists(bf):
                print(f"  [ERROR] Band file not found: {bf}")
                sys.exit(1)

        os.makedirs(args.output_dir, exist_ok=True)
        stacked_path = os.path.join(args.output_dir, "stacked_unseen.tif")
        stack_bands(args.bands, stacked_path)

    # ── Step 2: Load trained models ──────────────────────────────
    print("\n[STEP 2] Loading trained models ...")

    weights_path = os.path.join(MODELS_DIR, "saved_weights.h5")
    xgb_path = os.path.join(MODELS_DIR, "xgboost_classifier.pkl")

    if not os.path.exists(weights_path):
        print(f"  [ERROR] CNN weights not found: {weights_path}")
        print("  Run  python main.py  first to train the models.")
        sys.exit(1)

    if not os.path.exists(xgb_path):
        print(f"  [ERROR] XGBoost model not found: {xgb_path}")
        print("  Run  python main.py  first to train the models.")
        sys.exit(1)

    cnn = build_cnn(input_shape=(args.patch_size, args.patch_size, 5))
    cnn.load_weights(weights_path, by_name=True)
    print(f"  CNN weights loaded  ← {weights_path}")

    xgb_model = load_xgboost(MODELS_DIR)
    print(f"  XGBoost model loaded ← {xgb_path}")

    # ── Step 3: Generate classification map ──────────────────────
    print("\n[STEP 3] Generating classification map for unseen image ...")
    classes = ["vegetation", "water", "urban", "bare"]

    class_map = generate_classification_map(
        xgb_model=xgb_model,
        cnn=cnn,
        stacked_path=stacked_path,
        classes=classes,
        outputs_dir=args.output_dir,
        patch_size=args.patch_size,
        stride=args.stride,
    )

    # ── Done ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("   PREDICTION COMPLETE!")
    print(f"   Results saved to: {args.output_dir}/")
    print("   Files:")
    print("     • classification_map.png     (colour-coded land-cover map)")
    print("     • classification_map_legend.png  (map with legend)")
    print("     • classification_map.tif     (GeoTIFF for GIS software)")
    print("=" * 60)


if __name__ == "__main__":
    main()
