# DeepBoost — Hybrid CNN-XGBoost Multispectral Satellite Classifier

A hybrid deep learning framework for satellite image analysis that combines **CNN-based feature extraction** with **gradient-boosted decision trees (XGBoost)** for robust land surface classification.

> Replaces the traditional softmax classifier with XGBoost to capture complex nonlinear decision boundaries, enhancing classification robustness on multispectral Sentinel-2 imagery.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                   Sentinel-2  Bands                         │
│            B02  B03  B04  B08  B11  (.jp2)                  │
└──────────────────┬───────────────────────────────────────────┘
                   │  Band Stacking (rasterio)
                   ▼
         ┌─────────────────────┐
         │  Stacked GeoTIFF    │
         │  (5 bands, H × W)   │
         └────────┬────────────┘
                  │  Spectral-Index Labelling
                  │  (NDVI / NDWI / NDBI)
                  ▼
     ┌────────────────────────────┐
     │  64×64 Labelled Patches   │
     │  vegetation │ water │      │
     │  urban      │ bare  │      │
     └────────┬───────────────────┘
              │
              ▼
    ┌──────────────────────┐
    │  CNN Feature Extractor│     Conv2D → BN → Pool → Conv2D → BN → Pool
    │  (Keras / TensorFlow)│     → Conv2D → BN → GAP → Dense(256) → Dropout
    └────────┬─────────────┘
             │  256-d feature vectors
             ▼
    ┌──────────────────────┐
    │  XGBoost Classifier  │     300 trees, depth 6
    │  (multi:softprob)    │     L1/L2 regularisation
    └────────┬─────────────┘
             │
             ▼
    ┌──────────────────────┐
    │  Classification Map  │     Per-pixel land cover
    │  + Evaluation Report │     Confusion matrix, accuracy
    └──────────────────────┘
```

---

## Project Structure

```
CNN-XGB_Multispectral_Classifier/
├── main.py                  # TRAINING pipeline (run this first)
├── predict.py               # INFERENCE on unseen images (run after training)
├── postprocessing.py        # Classification map generation
├── requirements.txt         # Python dependencies
├── .gitignore
│
├── models/
│   ├── cnn_model.py         # CNN architecture + feature extraction
│   └── xgboost_model.py     # XGBoost training + evaluation
│
├── notebooks/               # Standalone step-by-step scripts
│   ├── preprocessing.py     # Band stacking + patch extraction
│   ├── patch_creation.py    # Patch extraction (standalone)
│   ├── cnn_training.py      # CNN training (standalone)
│   ├── feature_extraction.py# Feature extraction + t-SNE
│   └── xgboost_training.py  # XGBoost training + map (standalone)
│
├── data/
│   ├── raw/sentinel_scene_1/ # B02.jp2 – B11.jp2 (not tracked)
│   ├── processed/            # stacked_image.tif, patches/
│   └── features/             # train/test .npy feature vectors
│
├── plot_loss/                # Training results (loss curves)
├── outputs/                  # Classification maps for unseen images
└── tfenv/                    # Python virtual environment (not tracked)
```

---

## Setup

### 1. Create & activate the virtual environment

```bash
python -m venv tfenv
source tfenv/bin/activate        # Linux / macOS
tfenv\Scripts\activate           # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Place Sentinel-2 data

> **Note on Data:** This project currently trains and evaluates on a **single satellite image/scene**. If you want to test the model on different locations or gather more training data, you can download new Sentinel-2 imagery from **Google Earth Engine**, Copernicus Data Space, or USGS EarthExplorer.

Download a Sentinel-2 L1C/L2A scene and copy the band files into:

```
data/raw/sentinel_scene_1/
    B02.jp2   (Blue,  10 m)
    B03.jp2   (Green, 10 m)
    B04.jp2   (Red,   10 m)
    B08.jp2   (NIR,   10 m)
    B11.jp2   (SWIR,  20 m)
```

---

## Usage

### Step 1 — Train the model

```bash
python main.py
```

This will:
1. Stack the 5 bands into a single GeoTIFF
2. Extract 64×64 patches with heuristic spectral-index labels
3. Train the CNN feature extractor (25 epochs) and plot training curves
4. Train XGBoost on the 256-d CNN features
5. Evaluate on the validation set (confusion matrix, classification report)
6. Save trained models to `models/`

### Step 2 — Classify an unseen image

```bash
python predict.py --bands path/to/B02.jp2 path/to/B03.jp2 path/to/B04.jp2 path/to/B08.jp2 path/to/B11.jp2
```

Or if you already have a stacked GeoTIFF:
```bash
python predict.py --stacked path/to/new_scene.tif
```

### Step-by-step (from `notebooks/`)

```bash
cd notebooks
python preprocessing.py        # Stack bands
python patch_creation.py       # Extract patches
python cnn_training.py         # Train CNN
python feature_extraction.py   # Extract features + t-SNE
python xgboost_training.py     # Train XGBoost + classification map
```

---

## Outputs

### Training outputs (`plot_loss/`)

| File | Description |
|------|-------------|
| `training_curves.png` | CNN loss curves (train vs. validation) |

### Prediction outputs (`outputs/`)

| File | Description |
|------|-------------|
| `classification_map.png` | Full-resolution coloured land-cover map |
| `classification_map_legend.png` | Map with colour legend |
| `classification_map.tif` | GeoTIFF for GIS software |

---

## Classes

| Class | Colour | Spectral Index |
|-------|--------|----------------|
| Vegetation | 🟢 Forest Green | NDVI > 0.35 |
| Water | 🔵 Dodger Blue | NDWI > 0.20 |
| Urban | 🔴 Crimson | NDBI > 0.10, NDVI < 0.20 |
| Bare Soil | 🟤 Tan | NDVI < 0.15, NDWI < 0, NDBI < 0.10 |

---

## Key Dependencies

- TensorFlow / Keras ≥ 2.10
- XGBoost ≥ 1.7
- rasterio ≥ 1.3
- scikit-learn ≥ 1.2
- OpenCV (opencv-python) ≥ 4.7
- NumPy, Pandas, Matplotlib

---

## License

This project is for academic / educational purposes.
