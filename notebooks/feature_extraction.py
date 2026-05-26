"""
feature_extraction.py
----------------------
Standalone notebook-style script: load trained CNN weights, extract feature
vectors for all patches, save them as .npy, and visualise with t-SNE.
"""
import os
import sys
sys.path.append(os.path.abspath(".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from models.cnn_model import build_cnn, load_patches
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
import matplotlib.cm as cm

BASE_DIR     = os.path.abspath("..")
PATCHES_DIR  = os.path.join(BASE_DIR, "data", "processed", "patches")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "features")
MODELS_DIR   = os.path.join(BASE_DIR, "models")

CLASSES      = ["vegetation", "water", "urban", "bare"]
CLASS_PREFIX = "class_"
PATCH_SIZE   = 64
BANDS        = 5

os.makedirs(FEATURES_DIR, exist_ok=True)
cnn = build_cnn(input_shape=(PATCH_SIZE, PATCH_SIZE, BANDS))

weights_path = os.path.join(MODELS_DIR, "saved_weights.h5")
if os.path.exists(weights_path):
    cnn.load_weights(weights_path, by_name=True)
    print("Weights loaded ←", weights_path)
else:
    print("[WARN] No saved weights found")

X, y = load_patches(PATCHES_DIR, CLASSES, CLASS_PREFIX, PATCH_SIZE, BANDS)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_features = cnn.predict(X_train, batch_size=32, verbose=1)
test_features  = cnn.predict(X_test,  batch_size=32, verbose=1)

print("Train features:", train_features.shape)
print("Test  features:", test_features.shape)

np.save(os.path.join(FEATURES_DIR, "train_features.npy"), train_features)
np.save(os.path.join(FEATURES_DIR, "test_features.npy"),  test_features)
np.save(os.path.join(FEATURES_DIR, "train_labels.npy"), y_train)
np.save(os.path.join(FEATURES_DIR, "test_labels.npy"),  y_test)
print("Saved to", FEATURES_DIR)

# t-SNE visualisation
n_samples = min(500, len(train_features))
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
embedded = tsne.fit_transform(train_features[:n_samples])
labels_sub = y_train[:n_samples]

cmap = cm.get_cmap("tab10", len(CLASSES))
fig, ax = plt.subplots(figsize=(8, 6))
for idx, cls in enumerate(CLASSES):
    mask = labels_sub == idx
    ax.scatter(
        embedded[mask, 0],
        embedded[mask, 1],
        c=[cmap(idx)],
        label=cls.capitalize(),
        alpha=0.7,
        s=15,
    )

ax.set_title("t-SNE of CNN Feature Vectors")
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(os.path.abspath(".."), "outputs", "tsne_features.png"), dpi=120)
plt.show()