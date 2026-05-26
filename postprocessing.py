"""
postprocessing.py
------------------
Generate a full-resolution classification map by sliding the CNN + XGBoost
pipeline across the stacked satellite image.
"""
import os
import numpy as np
import cv2
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


# Colour palette for the four land-cover classes
CLASS_COLOURS = {
    "vegetation": (34, 139, 34),    # forest green
    "water":      (30, 144, 255),    # dodger blue
    "urban":      (220, 20, 60),     # crimson
    "bare":       (210, 180, 140),   # tan
}


def generate_classification_map(xgb_model, cnn, stacked_path, classes,
                                 outputs_dir, patch_size=64, stride=None):
    """
    Slide a window over the stacked GeoTIFF, extract CNN features for each
    patch, classify with XGBoost, and assemble a full classification map.

    Parameters
    ----------
    xgb_model   : trained XGBClassifier
    cnn         : Keras Model (feature extractor, no softmax head)
    stacked_path: path to multi-band GeoTIFF
    classes     : list of class names (order must match training labels)
    outputs_dir : directory to write outputs
    patch_size  : size of the sliding window (pixels)
    stride      : step between windows; defaults to patch_size (no overlap)
    """
    if stride is None:
        stride = patch_size

    os.makedirs(outputs_dir, exist_ok=True)

    with rasterio.open(stacked_path) as src:
        image = src.read()           # (bands, H, W)
        geo_meta = src.meta.copy()

    bands_count, height, width = image.shape
    print(f"  Image: {bands_count} bands, {height}×{width}")

    # Prepare the classification raster (initialise to -1 = unclassified)
    class_map = np.full((height, width), -1, dtype="int8")
    # Count how many patches contributed to each pixel (for majority voting)
    vote_count = np.zeros((height, width, len(classes)), dtype="int32")

    # Normalise the full image once (same as training: 0-255 → 0-1 float32)
    img_norm = image.astype("float32")
    for b in range(bands_count):
        bmin, bmax = np.percentile(img_norm[b], [2, 98])
        img_norm[b] = np.clip((img_norm[b] - bmin) / (bmax - bmin + 1e-8), 0, 1)

    total = 0
    batch_patches = []
    batch_coords = []
    batch_limit = 256  # process patches in batches for efficiency

    def _flush(batch_patches, batch_coords):
        """Run CNN + XGBoost on accumulated batch."""
        if not batch_patches:
            return
        X = np.array(batch_patches, dtype="float32")
        features = cnn.predict(X, batch_size=64, verbose=0)
        preds = xgb_model.predict(features)
        for (r, c), pred in zip(batch_coords, preds):
            vote_count[r:r + patch_size, c:c + patch_size, int(pred)] += 1

    for i in range(0, height - patch_size + 1, stride):
        for j in range(0, width - patch_size + 1, stride):
            patch = img_norm[:, i:i + patch_size, j:j + patch_size]

            # Skip mostly-zero patches
            if np.mean(patch == 0) > 0.5:
                continue

            # (bands, H, W) → (H, W, bands)
            patch_hwc = np.moveaxis(patch, 0, -1)

            # Pad or trim bands to match CNN input
            c = patch_hwc.shape[2]
            if c < bands_count:
                pad = np.zeros((patch_size, patch_size, bands_count - c), dtype="float32")
                patch_hwc = np.concatenate([patch_hwc, pad], axis=-1)
            else:
                patch_hwc = patch_hwc[:, :, :bands_count]

            batch_patches.append(patch_hwc)
            batch_coords.append((i, j))
            total += 1

            if len(batch_patches) >= batch_limit:
                _flush(batch_patches, batch_coords)
                batch_patches, batch_coords = [], []

    # Flush remaining
    _flush(batch_patches, batch_coords)
    print(f"  Classified {total} patches")

    # Majority vote
    class_map = np.argmax(vote_count, axis=-1).astype("int8")
    # Mark pixels that received no votes
    no_vote = vote_count.sum(axis=-1) == 0
    class_map[no_vote] = -1

    # --- Save coloured PNG -------------------------------------------------
    colour_array = np.zeros((height, width, 3), dtype="uint8")
    for idx, cls in enumerate(classes):
        colour = CLASS_COLOURS.get(cls, (128, 128, 128))
        mask = class_map == idx
        colour_array[mask] = colour
    # Unclassified → black
    colour_array[class_map == -1] = (0, 0, 0)

    map_path = os.path.join(outputs_dir, "classification_map.png")
    cv2.imwrite(map_path, cv2.cvtColor(colour_array, cv2.COLOR_RGB2BGR))
    print(f"  Saved classification map → {map_path}")

    # --- Save legend figure ------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(colour_array)
    ax.set_title("Land-Cover Classification Map", fontsize=14, fontweight="bold")
    ax.axis("off")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=np.array(CLASS_COLOURS.get(cls, (128,128,128)))/255.0,
                             label=cls.capitalize()) for cls in classes]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=11,
              framealpha=0.9, edgecolor="black")

    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "classification_map_legend.png"), dpi=150)
    plt.close()

    # --- Save as single-band GeoTIFF (for GIS) ----------------------------
    geo_meta.update(driver="GTiff", count=1, dtype="int16")
    tif_path = os.path.join(outputs_dir, "classification_map.tif")
    with rasterio.open(tif_path, "w", **geo_meta) as dst:
        dst.write(class_map.astype("int16"), 1)
    print(f"  Saved GeoTIFF → {tif_path}")

    return class_map
