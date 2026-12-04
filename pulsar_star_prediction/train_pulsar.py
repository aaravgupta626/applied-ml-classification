"""Pulsar star prediction with XGBoost (HTRU2 data).

Loads the bundled train/test CSVs in ``data/``, fits a default
``XGBClassifier`` exactly as in the original project, and prints the
confusion matrix, classification report and feature importances.

Run from the repo root::

    python pulsar_star_prediction/train_pulsar.py

Data: HTRU2 (High Time Resolution Universe Survey), UCI Machine Learning
Repository, https://archive.ics.uci.edu/dataset/372/htru2 — 17,898
candidates, 1,639 real pulsars (9.2%). The bundled CSVs are a stratified
train/test split (11,991 / 5,907, random_state=42) of the full UCI file;
see ``scripts/download_data.py`` to reproduce them.
"""

from pathlib import Path

import pandas as pd
import xgboost as xg
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TARGET = "target_class"
FEATURES = [
    "Mean of the integrated profile",
    "Standard deviation of the integrated profile",
    "Excess kurtosis of the integrated profile",
    "Skewness of the integrated profile",
    "Mean of the DM-SNR curve",
    "Standard deviation of the DM-SNR curve",
    "Excess kurtosis of the DM-SNR curve",
    "Skewness of the DM-SNR curve",
]


def main() -> None:
    train_df = pd.read_csv(DATA / "pulsar-star-prediction-train.csv")
    test_df = pd.read_csv(DATA / "pulsar-star-prediction-test.csv")

    print(f"train: {train_df.shape}, test: {test_df.shape}")
    print("missing values (train):", int(train_df.isnull().sum().sum()))
    print("missing values (test):", int(test_df.isnull().sum().sum()))
    print("train class counts:\n", train_df[TARGET].value_counts().to_string())
    print("test class counts:\n", test_df[TARGET].value_counts().to_string())

    x_train, y_train = train_df[FEATURES], train_df[TARGET]
    x_test, y_test = test_df[FEATURES], test_df[TARGET]

    model = xg.XGBClassifier()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    print("\nConfusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    importances = pd.Series(model.feature_importances_, index=FEATURES)
    print("Feature importances (gain):")
    print(importances.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
