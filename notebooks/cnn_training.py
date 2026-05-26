"""
cnn_training.py
----------------
Standalone notebook-style script: build the CNN, load patches, train
with a temporary softmax head, and save training curves.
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
from keras.layers import Dense
from keras.models import Model
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint

BASE_DIR = os.path.abspath("..")
PATCHES_DIR = os.path.join(BASE_DIR, "data", "processed", "patches")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "features")
MODELS_DIR = os.path.join(BASE_DIR, "models")

CLASSES = ["vegetation", "water", "urban", "bare"]
CLASS_PREFIX = "class_"
PATCH_SIZE = 64
BANDS = 5

cnn = build_cnn(input_shape=(PATCH_SIZE, PATCH_SIZE, BANDS))
cnn.summary()

X, y = load_patches(PATCHES_DIR, CLASSES, CLASS_PREFIX, PATCH_SIZE, BANDS)
print(f"Loaded {len(X)} patches – shape: {X.shape}")

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

os.makedirs(MODELS_DIR, exist_ok=True)
weights_path = os.path.join(MODELS_DIR, "saved_weights.h5")

out = Dense(len(CLASSES), activation="softmax", name="softmax_head")(cnn.output)
classifier = Model(cnn.input, out)
classifier.compile(
    optimizer=Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = classifier.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=25,
    batch_size=32,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(weights_path, save_best_only=True),
    ],
)

print("Best weights saved →", weights_path)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history["loss"], label="Train loss")
ax1.plot(history.history["val_loss"], label="Val loss")
ax1.set_title("Loss")
ax1.legend()
ax1.set_xlabel("Epoch")

ax2.plot(history.history["accuracy"], label="Train acc")
ax2.plot(history.history["val_accuracy"], label="Val acc")
ax2.set_title("Accuracy")
ax2.legend()
ax2.set_xlabel("Epoch")

plt.tight_layout()
plt.savefig(os.path.join(os.path.abspath(".."), "outputs", "training_curves.png"), dpi=120)
plt.show()