"""Gender classification from voice acoustics with a Random Forest.

Loads the bundled train/test CSVs in ``data/``, fits a
``RandomForestClassifier`` (50 trees, as in the original project) and
prints the confusion matrix, classification report and feature
importances.

Run from the repo root::

    python gender_voice_classification/train_voice.py

Data: "Gender Recognition by Voice" (Kory Becker / primaryobjects),
https://github.com/primaryobjects/voice-gender - 3,168 voice samples
with 20 acoustic features each, 1,584 male / 1,584 female. The bundled
CSVs are a stratified train/test split (2,122 / 1,046, random_state=42)
of the full file, with the label encoded as 0 = male, 1 = female;
see ``scripts/download_data.py`` to reproduce them.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TARGET = "label"
FEATURES = [
    "meanfreq", "sd", "median", "Q25", "Q75", "IQR", "skew", "kurt",
    "sp.ent", "sfm", "mode", "centroid", "meanfun", "minfun", "maxfun",
    "meandom", "mindom", "maxdom", "dfrange", "modindx",
]


def main() -> None:
    train_df = pd.read_csv(DATA / "gender-voice-train.csv")
    test_df = pd.read_csv(DATA / "gender-voice-test.csv")

    print(f"train: {train_df.shape}, test: {test_df.shape}")
    print("missing values (train):", int(train_df.isnull().sum().sum()))
    print("missing values (test):", int(test_df.isnull().sum().sum()))
    print("train class counts (0 = male, 1 = female):")
    print(train_df[TARGET].value_counts().to_string())
    print("test class counts (0 = male, 1 = female):")
    print(test_df[TARGET].value_counts().to_string())

    x_train, y_train = train_df[FEATURES], train_df[TARGET]
    x_test, y_test = test_df[FEATURES], test_df[TARGET]

    # random_state=42 was added when packaging this repo: the original
    # project did not set a seed, so its forest differed slightly on
    # every run. The model and hyperparameters are otherwise unchanged.
    model = RandomForestClassifier(n_jobs=-1, n_estimators=50, random_state=42)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    print("\nConfusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    importances = pd.Series(model.feature_importances_, index=FEATURES)
    print("Feature importances (mean decrease in impurity):")
    print(importances.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
