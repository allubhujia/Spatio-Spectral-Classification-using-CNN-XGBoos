import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)

def train_xgboost(train_features: np.ndarray,
                  train_labels: np.ndarray,
                  models_dir: str,
                  n_estimators: int = 300,
                  max_depth: int = 6,
                  learning_rate: float = 0.10,
                  reg_alpha: float = 0.10,
                  reg_lambda: float = 1.00,
                  subsample: float = 0.80,
                  colsample_bytree: float = 0.80) -> XGBClassifier:

    os.makedirs(models_dir, exist_ok=True)

    num_classes = len(np.unique(train_labels))

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train_features,
        train_labels,
        eval_set=[(train_features, train_labels)],
        verbose=50,
    )

    model_path = os.path.join(models_dir, "xgboost_classifier.pkl")
    with open(model_path, "wb") as fh:
        pickle.dump(model, fh)

    return model


def evaluate_model(model: XGBClassifier,
                   test_features: np.ndarray,
                   test_labels: np.ndarray,
                   classes: list,
                   outputs_dir: str):
    os.makedirs(outputs_dir, exist_ok=True)

    predictions = model.predict(test_features)
    probabilities = model.predict_proba(test_features)

    acc = accuracy_score(test_labels, predictions)
    print(f"\nTest Accuracy: {acc:.4f}\n")

    report = classification_report(
        test_labels,
        predictions,
        target_names=classes,
        zero_division=0,
    )
    print(report)

    csv_path = os.path.join(outputs_dir, "predictions.csv")
    df = pd.DataFrame({
        "true_label": [classes[i] for i in test_labels],
        "predicted_label": [classes[i] for i in predictions],
        **{f"prob_{cls}": probabilities[:, idx] for idx, cls in enumerate(classes)}
    })
    df.to_csv(csv_path, index=False)

    cm = confusion_matrix(test_labels, predictions)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    ).plot(ax=ax, colorbar=True)

    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    rpt_path = os.path.join(outputs_dir, "classification_report.txt")
    with open(rpt_path, "w") as fh:
        fh.write(f"Accuracy : {acc:.4f}\n\n")
        fh.write(report)

    return predictions, probabilities


def load_xgboost(models_dir: str) -> XGBClassifier:
    path = os.path.join(models_dir, "xgboost_classifier.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved XGBoost model at: {path}")
    with open(path, "rb") as fh:
        model = pickle.load(fh)
    return model
