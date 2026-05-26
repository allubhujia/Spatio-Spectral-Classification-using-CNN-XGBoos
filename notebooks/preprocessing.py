"""
preprocessing.py
-----------------
Band stacking and patch extraction utilities for Sentinel-2 imagery.

Functions:
    stack_bands      – Merge individual band files into a single multi-band GeoTIFF.
    extract_patches  – Extract labelled image patches using spectral-index heuristics
                       and save them as PNG files for CNN training.
"""
import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Band stacking
# ---------------------------------------------------------------------------
def stack_bands(band_files, output_path):
    """Read individual Sentinel-2 band files and write a single stacked GeoTIFF."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    bands = []
    meta = None
    target_shape = None

    for i, file in enumerate(band_files):
        with rasterio.open(file) as src:
            if i == 0:
                meta = src.meta.copy()
                target_shape = (src.height, src.width)
                band = src.read(1)
            else:
                band = src.read(
                    1,
                    out_shape=target_shape,
                    resampling=Resampling.bilinear,
                )
            bands.append(band)

    stacked = np.stack(bands)
    meta.update(
        count=len(bands),
        height=target_shape[0],
        width=target_shape[1],
        driver="GTiff",
        dtype=stacked.dtype,
    )

    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(stacked)

    print(f"  Stacked {len(bands)} bands → {output_path}")
    return stacked


# ---------------------------------------------------------------------------
# Patch extraction (numpy-array based, for quick in-memory use)
# ---------------------------------------------------------------------------
def extract_patches_array(image, patch_size=16, stride=16):
    """Tile a (bands, H, W) numpy array into overlapping patches."""
    bands, height, width = image.shape
    patches = []
    for i in range(0, height - patch_size + 1, stride):
        for j in range(0, width - patch_size + 1, stride):
            patch = image[:, i:i + patch_size, j:j + patch_size]
            patches.append(patch)
    return np.array(patches)


# ---------------------------------------------------------------------------
# Spectral-index helpers (used by the heuristic labeller)
# ---------------------------------------------------------------------------
def _compute_ndvi(nir, red):
    """Normalised Difference Vegetation Index."""
    return (nir.astype("float32") - red.astype("float32")) / \
           (nir.astype("float32") + red.astype("float32") + 1e-8)


def _compute_ndwi(green, nir):
    """Normalised Difference Water Index."""
    return (green.astype("float32") - nir.astype("float32")) / \
           (green.astype("float32") + nir.astype("float32") + 1e-8)


def _compute_ndbi(swir, nir):
    """Normalised Difference Built-up Index."""
    return (swir.astype("float32") - nir.astype("float32")) / \
           (swir.astype("float32") + nir.astype("float32") + 1e-8)


# ---------------------------------------------------------------------------
# File-based patch extraction with spectral-index pseudo-labelling
# ---------------------------------------------------------------------------
def extract_patches(stacked_path, patches_dir, classes, class_prefix="class_",
                    patch_size=64, stride=None, max_patches_per_class=200):
    """
    Extract patches from a stacked GeoTIFF and assign heuristic land-cover
    labels using spectral indices (NDVI, NDWI, NDBI).

    Band order assumed:  B02 (blue), B03 (green), B04 (red), B08 (NIR), B11 (SWIR).

    Labelling thresholds (adjustable):
        vegetation : NDVI  > 0.35
        water      : NDWI  > 0.20
        urban      : NDBI  > 0.10  AND  NDVI < 0.20
        bare       : NDVI  < 0.15  AND  NDWI < 0.0  AND  NDBI < 0.10
    """
    if stride is None:
        stride = patch_size  # non-overlapping by default

    # Create class directories
    for cls in classes:
        os.makedirs(os.path.join(patches_dir, class_prefix + cls), exist_ok=True)

    with rasterio.open(stacked_path) as src:
        image = src.read()  # shape: (bands, H, W)

    bands, height, width = image.shape
    print(f"  Image shape: {image.shape}")

    # Band indices (Sentinel-2 order as stacked)
    blue, green, red, nir, swir = 0, 1, 2, 3, 4

    counters = {cls: 0 for cls in classes}
    total_patches = 0

    for i in range(0, height - patch_size + 1, stride):
        for j in range(0, width - patch_size + 1, stride):
            patch = image[:, i:i + patch_size, j:j + patch_size]

            # Skip patches with too many no-data / zero pixels
            if np.mean(patch == 0) > 0.3:
                continue

            # Compute mean spectral indices over the patch
            nir_patch = patch[nir].astype("float32")
            red_patch = patch[red].astype("float32")
            green_patch = patch[green].astype("float32")
            swir_patch = patch[swir].astype("float32")

            ndvi = np.mean(_compute_ndvi(nir_patch, red_patch))
            ndwi = np.mean(_compute_ndwi(green_patch, nir_patch))
            ndbi = np.mean(_compute_ndbi(swir_patch, nir_patch))

            # Assign label based on thresholds
            label = None
            if ndvi > 0.35:
                label = "vegetation"
            elif ndwi > 0.20:
                label = "water"
            elif ndbi > 0.10 and ndvi < 0.20:
                label = "urban"
            elif ndvi < 0.15 and ndwi < 0.0 and ndbi < 0.10:
                label = "bare"

            if label is None or label not in classes:
                continue
            if counters[label] >= max_patches_per_class:
                continue

            # Save patch as PNG (first 3 bands → BGR for OpenCV)
            vis = patch[:3]  # B02, B03, B04
            vis = np.moveaxis(vis, 0, -1)  # → (H, W, 3)
            # Normalise to 0-255
            vmin, vmax = np.percentile(vis, [2, 98])
            vis = np.clip((vis - vmin) / (vmax - vmin + 1e-8) * 255, 0, 255).astype("uint8")

            fname = f"patch_{i:05d}_{j:05d}.png"
            cv2.imwrite(os.path.join(patches_dir, class_prefix + label, fname), vis)
            counters[label] += 1
            total_patches += 1

            # Early exit when all classes are full
            if all(c >= max_patches_per_class for c in counters.values()):
                break
        if all(c >= max_patches_per_class for c in counters.values()):
            break

    print(f"  Extracted {total_patches} patches:")
    for cls in classes:
        print(f"    {class_prefix}{cls}: {counters[cls]}")


# ---------------------------------------------------------------------------
# Standalone execution (preview + demo)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
    RAW_DIR = os.path.join(BASE_DIR, "data", "raw", "sentinel_scene_1")
    PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
    STACKED_PATH = os.path.join(PROCESSED_DIR, "stacked_image.tif")

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    BAND_FILES = [
        os.path.join(RAW_DIR, "B02.jp2"),
        os.path.join(RAW_DIR, "B03.jp2"),
        os.path.join(RAW_DIR, "B04.jp2"),
        os.path.join(RAW_DIR, "B08.jp2"),
        os.path.join(RAW_DIR, "B11.jp2"),
    ]

    print("Band files:", BAND_FILES)
    stack_bands(BAND_FILES, STACKED_PATH)
    print("Stacked image →", STACKED_PATH)

    with rasterio.open(STACKED_PATH) as src:
        meta = src.meta
        image = src.read(window=((0, 1000), (0, 1000)))
        print("Shape:", image.shape)
        print("CRS:", meta.get("crs"))
        print("dtype:", meta.get("dtype"))
        print("Bands:", meta.get("count"))

    # True-colour preview
    rgb = np.stack([image[2], image[1], image[0]], axis=-1)
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(rgb)
    ax.set_title("True-colour preview (B04 / B03 / B02)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(PROCESSED_DIR, "rgb_preview.png"), dpi=120)
    print("Saved rgb_preview.png")

    patches = extract_patches_array(image)
    print("Extracted patches shape:", patches.shape)