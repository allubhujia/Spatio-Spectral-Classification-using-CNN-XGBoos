"""
patch_creation.py
------------------
Standalone notebook-style script: extract labelled patches from the stacked
satellite image and preview one sample per class.
"""
import os
import sys
sys.path.append(os.path.join(os.path.abspath(".."),))

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from notebooks.preprocessing import extract_patches

BASE_DIR = os.path.abspath("..")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
STACKED_PATH = os.path.join(PROCESSED_DIR, "stacked_image.tif")
PATCHES_DIR = os.path.join(PROCESSED_DIR, "patches")

CLASSES      = ["vegetation", "water", "urban", "bare"]
CLASS_PREFIX = "class_"
PATCH_SIZE   = 64

extract_patches(
    stacked_path=STACKED_PATH,
    patches_dir=PATCHES_DIR,
    classes=CLASSES,
    class_prefix=CLASS_PREFIX,
    patch_size=PATCH_SIZE,
)

print("Patch counts:")
for cls in CLASSES:
    cls_dir = os.path.join(PATCHES_DIR, CLASS_PREFIX + cls)
    n = len([f for f in os.listdir(cls_dir) if f.endswith(".png")]) if os.path.isdir(cls_dir) else 0
    print(f"  {CLASS_PREFIX}{cls}: {n}")

fig, axes = plt.subplots(1, len(CLASSES), figsize=(14, 4))
for ax, cls in zip(axes, CLASSES):
    cls_dir = os.path.join(PATCHES_DIR, CLASS_PREFIX + cls)
    files = sorted(os.listdir(cls_dir)) if os.path.isdir(cls_dir) else []
    if files:
        img = cv2.cvtColor(cv2.imread(os.path.join(cls_dir, files[0])), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
    ax.set_title(cls.capitalize(), fontsize=11)
    ax.axis("off")

plt.suptitle("Sample Patch per Class", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PROCESSED_DIR, "sample_patches.png"), dpi=120)
plt.show()
