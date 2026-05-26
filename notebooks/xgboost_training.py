"""
xgboost_training.py
--------------------
Standalone notebook-style script: load CNN features, train XGBoost,
evaluate, plot feature importances, and generate the classification map.
"""
import os
import sys
sys.path.append(os.path.abspath(".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from models.xgboost_model import train_xgboost, evaluate_model
from models.cnn_model import build_cnn
from postprocessing import generate_classification_map

BASE_DIR     = os.path.abspath("..")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "features")
MODELS_DIR   = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR  = os.path.join(BASE_DIR, "outputs")
STACKED_PATH = os.path.join(BASE_DIR, "data", "processed", "stacked_image.tif")

CLASSES = ["vegetation", "water", "urban", "bare"]

os.makedirs(OUTPUTS_DIR, exist_ok=True)

train_features = np.load(os.path.join(FEATURES_DIR, "train_features.npy"))
test_features  = np.load(os.path.join(FEATURES_DIR, "test_features.npy"))
y_train        = np.load(os.path.join(FEATURES_DIR, "train_labels.npy"))
y_test         = np.load(os.path.join(FEATURES_DIR, "test_labels.npy"))

xgb = train_xgboost(
    train_features=train_features,
    train_labels=y_train,
    models_dir=MODELS_DIR,
    n_estimators=300,
    max_depth=6,
    learning_rate=0.10,
    reg_alpha=0.10,
    reg_lambda=1.00,
)

predictions, probabilities = evaluate_model(
    model=xgb,
    test_features=test_features,
    test_labels=y_test,
    classes=CLASSES,
    outputs_dir=OUTPUTS_DIR,
)

# Feature importance plot
importances = xgb.feature_importances_
top_k = 20
top_idx = np.argsort(importances)[-top_k:][::-1]

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(range(top_k), importances[top_idx][::-1])
ax.set_yticks(range(top_k))
ax.set_yticklabels([f"feat_{i}" for i in top_idx[::-1]])
ax.set_xlabel("Importance")
ax.set_title(f"Top-{top_k} XGBoost Feature Importances")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "feature_importance.png"), dpi=120)
plt.show()

# Classification map
cnn = build_cnn(input_shape=(64, 64, 5))
weights_path = os.path.join(MODELS_DIR, "saved_weights.h5")
if os.path.exists(weights_path):
    cnn.load_weights(weights_path, by_name=True)

generate_classification_map(
    xgb_model=xgb,
    cnn=cnn,
    stacked_path=STACKED_PATH,
    classes=CLASSES,
    outputs_dir=OUTPUTS_DIR,
    patch_size=64,
)

print("Classification map saved to", OUTPUTS_DIR)