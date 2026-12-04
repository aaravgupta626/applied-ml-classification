"""Re-download the two upstream datasets and rebuild the bundled splits.

The original train/test CSVs for these projects were hosted on an S3
bucket (``student-datasets-bucket``) that no longer exists, so the
bundled files in ``data/`` were rebuilt from the same upstream sources:

* Pulsar - HTRU2, UCI Machine Learning Repository:
  https://archive.ics.uci.edu/static/public/372/htru2.zip
  (17,898 rows: 16,259 non-pulsars, 1,639 pulsars)
* Voice - "Gender Recognition by Voice", primaryobjects:
  https://raw.githubusercontent.com/primaryobjects/voice-gender/master/voice.csv
  (3,168 rows: 1,584 male, 1,584 female)

The script verifies the row/class counts against those known totals,
then makes the same stratified splits used for the bundled files
(train 11,991 / test 5,907 for pulsar; train 2,122 / test 1,046 for
voice; ``random_state=42``). The splits are fresh - the original
S3 split files are gone, so the exact original row assignments cannot
be recovered. Column order and names match the original project files
(target column first).

Usage (from the repo root)::

    python scripts/download_data.py
"""

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

HTRU2_URL = "https://archive.ics.uci.edu/static/public/372/htru2.zip"
VOICE_URL = "https://raw.githubusercontent.com/primaryobjects/voice-gender/master/voice.csv"

PULSAR_COLUMNS = [
    "target_class",
    "Mean of the integrated profile",
    "Standard deviation of the integrated profile",
    "Excess kurtosis of the integrated profile",
    "Skewness of the integrated profile",
    "Mean of the DM-SNR curve",
    "Standard deviation of the DM-SNR curve",
    "Excess kurtosis of the DM-SNR curve",
    "Skewness of the DM-SNR curve",
]


def fetch_pulsar() -> pd.DataFrame:
    resp = requests.get(HTRU2_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        raw = pd.read_csv(zf.open("HTRU_2.csv"), header=None)
    raw.columns = PULSAR_COLUMNS[1:] + ["target_class"]
    df = raw[PULSAR_COLUMNS]
    assert len(df) == 17898, len(df)
    assert df["target_class"].value_counts().to_dict() == {0: 16259, 1: 1639}
    return df


def fetch_voice() -> pd.DataFrame:
    resp = requests.get(VOICE_URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    assert len(df) == 3168, len(df)
    assert df["label"].value_counts().to_dict() == {"male": 1584, "female": 1584}
    df["label"] = df["label"].map({"male": 0, "female": 1})
    return df[["label"] + [c for c in df.columns if c != "label"]]


def main() -> None:
    DATA.mkdir(exist_ok=True)

    pulsar = fetch_pulsar()
    p_train, p_test = train_test_split(
        pulsar, train_size=11991, random_state=42, stratify=pulsar["target_class"]
    )
    p_train.to_csv(DATA / "pulsar-star-prediction-train.csv", index=False)
    p_test.to_csv(DATA / "pulsar-star-prediction-test.csv", index=False)
    print(f"pulsar: train {p_train.shape}, test {p_test.shape}")

    voice = fetch_voice()
    v_train, v_test = train_test_split(
        voice, train_size=2122, random_state=42, stratify=voice["label"]
    )
    v_train.to_csv(DATA / "gender-voice-train.csv", index=False)
    v_test.to_csv(DATA / "gender-voice-test.csv", index=False)
    print(f"voice: train {v_train.shape}, test {v_test.shape}")


if __name__ == "__main__":
    main()
