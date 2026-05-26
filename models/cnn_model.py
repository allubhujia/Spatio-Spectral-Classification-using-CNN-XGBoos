import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, BatchNormalization, GlobalAveragePooling2D, Dense, Dropout, RandomFlip, RandomRotation
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras import regularizers

def build_cnn(input_shape=(64,64,5), num_features=256):
    inputs = Input(shape=input_shape, name="patch_input")

    # Data Augmentation to artificially create more training data and stop overfitting
    x = RandomFlip("horizontal_and_vertical")(inputs)
    x = RandomRotation(0.2)(x)

    x = Conv2D(32, (3, 3), activation="relu", padding="same", kernel_regularizer=regularizers.l2(0.01))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.3)(x)

    x = Conv2D(64, (3, 3),activation="relu", padding="same", kernel_regularizer=regularizers.l2(0.01))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.4)(x)

    x = Conv2D(128, (3,3),activation="relu", padding="same", kernel_regularizer=regularizers.l2(0.01))(x)
    x = BatchNormalization()(x)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)

    x = Dense(num_features, activation="relu", kernel_regularizer=regularizers.l2(0.01))(x)
    x = Dropout(0.5)(x)

    model = Model(inputs, x, name="CNN_Feature_Extractor")
    return model

def _build_classifier(cnn: Model, num_classes: int) -> Model:
    out = Dense(num_classes, activation="softmax", name="softmax_head")(cnn.output)
    classifier = Model(cnn.input, out, name="CNN_Classifier_Temp")
    classifier.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return classifier

def load_patches(patches_dir: str, classes: list, class_prefix: str="class_", patch_size: int=64, bands: int=5):
    X, y = [], []
    label_map = {cls: idx for idx, cls in enumerate(classes)}
    for cls in classes:
        cls_dir = os.path.join(patches_dir, class_prefix + cls)
        if not os.path.isdir(cls_dir):
            continue

        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".png", ".jpg", ".tif"))]

        for fname in files:
            img = cv2.imread(os.path.join(cls_dir, fname), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue

            if img.ndim == 2:
                img = np.stack([img] * min(bands, 3), axis=-1)

            img = cv2.resize(img, (patch_size, patch_size))
            img = img.astype("float32") / 255.0

            c = img.shape[2] if img.ndim == 3 else 1
            if c < bands:
                pad = np.zeros((patch_size, patch_size, bands - c), dtype="float32")
                img = np.concatenate([img, pad], axis=-1)
            else:
                img = img[:, :, :bands]

            X.append(img)
            y.append(label_map[cls])

    return np.array(X, dtype="float32"), np.array(y, dtype="int32")

def extract_features(cnn: Model, patches_dir: str, classes: list, class_prefix: str = "class_", features_dir: str = "data/features", models_dir: str = "models", patch_size: int = 64, bands: int = 5, test_size: float = 0.20, pretrain: bool = True, epochs: int = 25, batch_size: int = 32):
    os.makedirs(features_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    weights_path = os.path.join(models_dir, "saved_weights.h5")

    X, y = load_patches(patches_dir, classes, class_prefix, patch_size, bands)

    if len(X) == 0:
        raise ValueError("No patches found.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    history = None
    if pretrain:
        classifier = _build_classifier(cnn, num_classes=len(classes))
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ModelCheckpoint(weights_path, save_best_only=True, verbose=1),
        ]
        history = classifier.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
        )
        cnn.load_weights(weights_path, by_name=True)

    train_features = cnn.predict(X_train, batch_size=batch_size, verbose=1)
    test_features = cnn.predict(X_test, batch_size=batch_size, verbose=1)

    np.save(os.path.join(features_dir, "train_features.npy"), train_features)
    np.save(os.path.join(features_dir, "test_features.npy"), test_features)
    np.save(os.path.join(features_dir, "train_labels.npy"), y_train)
    np.save(os.path.join(features_dir, "test_labels.npy"), y_test)

    return train_features, y_train, test_features, y_test, history
