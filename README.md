# Applied ML: Classification

Two end-to-end binary classification projects: finding rare pulsar stars
in radio-survey data with XGBoost, and telling male from female voices
from acoustic features with a Random Forest. Both were originally built
in 2020; this repo packages them with the data bundled, the code cleaned
up, and the results re-verified by a fresh run (December 2026).

## Projects

| Project | Model | Data | Test accuracy |
|---|---|---|---|
| [Pulsar star prediction](pulsar_star_prediction/) | XGBoost | HTRU2 (17,898 candidates) | 0.98 |
| [Gender classification from voice](gender_voice_classification/) | Random forest (50 trees) | Voice acoustics (3,168 samples) | 0.98 |

---

## 1. Pulsar star prediction

### The question

A **pulsar** is a rapidly rotating neutron star. Its beam of radio
emission sweeps past Earth once per rotation, producing a regular pulse
— which makes pulsars useful probes of space-time, the interstellar
medium, and extreme states of matter. Surveys like the High Time
Resolution Universe Survey (HTRU) record thousands of candidate
signals, but almost all of them are radio frequency interference (RFI)
or noise. Finding the genuine pulsars by eye is slow and unreliable,
so candidates are classified automatically from statistics of their
folded pulse profile and dispersion-measure (DM-SNR) curve.

The task is binary classification: real pulsar (`1`) vs. RFI/noise
(`0`). The catch is the imbalance — only about 9% of candidates are
real pulsars — so overall accuracy is misleading on its own. What
matters is how many real pulsars the model finds (**recall**) and how
many of its pulsar calls are right (**precision**).

### Method

- **Data:** HTRU2 — 17,898 candidates, each with 8 continuous features
  (mean, standard deviation, excess kurtosis and skewness of the
  integrated pulse profile, plus the same four statistics of the
  DM-SNR curve) and a class label. No missing values.
- **Split:** 11,991 train / 5,907 test (stratified; train has 1,098
  pulsars, test has 541).
- **Model:** `XGBClassifier` with library defaults — no tuning.
  Gradient-boosted trees suit the skewed, heavy-tailed profile
  statistics without any scaling.
- **Evaluation:** confusion matrix and classification report on the
  held-out test set, plus XGBoost feature importances.

### Results — verified by re-run, December 2026

Re-ran end to end on the bundled data (see "Reproducibility" below for
why the split differs from the original):

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Noise / RFI (0) | 0.99 | 0.99 | 0.99 | 5,366 |
| Pulsar (1) | 0.91 | 0.86 | 0.89 | 541 |
| **Accuracy** | | | **0.98** | 5,907 |

Confusion matrix (rows = actual, columns = predicted):

```
[[5320,   46],
 [  74,  467]]
```

467 of 541 real pulsars found, 74 missed, 46 noise candidates falsely
flagged. The original 2020 run (on the original train/test files,
which no longer exist — see below) reported the same picture:
accuracy 0.98, pulsar precision 0.93 / recall 0.84, confusion matrix
`[[5348, 33], [82, 444]]`.

Feature importances are dominated by one feature: **excess kurtosis
of the integrated profile (0.72)**, followed by standard deviation of
the DM-SNR curve (0.06). In other words, how sharply peaked the
folded pulse profile is carries most of the signal.

### What I'd do next

- **Handle the imbalance properly.** The model's main failure mode is
  missed pulsars (74 false negatives vs. 46 false positives). Try
  `scale_pos_weight`, class-weighted sampling, or threshold tuning on
  the predicted probabilities — and judge by pulsar recall / PR-AUC
  rather than accuracy.
- **Tune the model.** A small grid over `max_depth`, `learning_rate`
  and `n_estimators`, with cross-validation, instead of the defaults.
- **Compare models.** Logistic regression and a random forest as
  baselines, and check whether the kurtosis finding holds across them
  or is XGBoost-specific.
- **Calibrate the decision threshold** for the survey use case: a
  missed pulsar is lost science, a false alarm just costs a human a
  look, so the operating point should probably favour recall.

---

## 2. Gender classification from voice

### The question

Male and female voices differ systematically in their acoustics —
fundamental frequency, spectral shape, formants — because of
differences in vocal-fold length and vocal-tract size. Given only
numerical summaries of a voice recording (no audio, no words), can a
classifier tell whether the speaker is male or female?

### Method

- **Data:** 3,168 voice samples, each with 20 acoustic features:
  mean/median frequency, quantiles, skew, kurtosis, spectral entropy
  and flatness, mode, centroid, fundamental-frequency statistics
  (`meanfun`, `minfun`, `maxfun`), dominant-frequency statistics
  (`meandom`, `mindom`, `maxdom`, `dfrange`) and `modindx`. No
  missing values. Classes are balanced: 1,584 male / 1,584 female.
- **Split:** 2,122 train / 1,046 test (stratified; 1,061 per class in
  train, 523 per class in test).
- **Model:** `RandomForestClassifier` with 50 trees — an ensemble of
  decision trees, each trained on a bootstrap sample with a random
  subset of features at each split, voting on the final label. Random
  forests handle the correlated acoustic features well and need no
  feature scaling.
- **Evaluation:** confusion matrix and classification report on the
  held-out test set, plus feature importances.

### Results — verified by re-run, December 2026

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Male (0) | 0.99 | 0.97 | 0.98 | 523 |
| Female (1) | 0.97 | 0.99 | 0.98 | 523 |
| **Accuracy** | | | **0.98** | 1,046 |

Confusion matrix (rows = actual, columns = predicted):

```
[[508,  15],
 [  7, 516]]
```

15 male voices called female, 7 female voices called male. The
original 2020 run reported essentially the same result: accuracy
0.98, confusion matrix `[[532, 15], [8, 491]]`, precision/recall/F1
0.97–0.99 for both classes.

The most important feature is **mean fundamental frequency
(`meanfun`, 0.32)**, as expected — adult male voices typically sit
around 85–155 Hz and female voices around 165–255 Hz — followed by
`IQR` (0.23) and `Q25` (0.14).

### What I'd do next

- **Test on genuinely new voices**, not just a held-out split of the
  same corpora — the dataset mixes four speech corpora, and a
  corpus-wise split would test whether the model generalises across
  recording conditions.
- **Try a simpler model.** A single threshold on `meanfun` is the
  classic result for this dataset (reportedly ~99% with a 0–280 Hz
  frequency range); comparing the forest against that baseline would
  show what the other 19 features actually add.
- **Check the errors.** The 22 misclassified voices are the
  interesting cases — are they ambiguous even to a human listener, or
  is there a systematic pattern (e.g. a particular corpus)?
- **More trees / tuned depth.** 50 trees was the original choice;
  check whether more trees or a tuned `max_depth` changes anything
  (likely not much at 98%).

---

## How to run

```bash
pip install -r requirements.txt

# Either project, from the repo root:
python pulsar_star_prediction/train_pulsar.py
python gender_voice_classification/train_voice.py

# Or open the notebooks (same pipeline, with plots):
#   pulsar_star_prediction/pulsar_star_prediction.ipynb
#   gender_voice_classification/gender_voice_classification.ipynb
```

Each project also has a standalone `.py` script that runs the full
pipeline and prints the confusion matrix, classification report and
feature importances.

## Data sources and reproducibility

The data files in `data/` are bundled with the repo (2.7 MB total):

| File | Rows | Source |
|---|---|---|
| `pulsar-star-prediction-train.csv` / `-test.csv` | 11,991 / 5,907 | HTRU2, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/372/htru2 |
| `gender-voice-train.csv` / `-test.csv` | 2,122 / 1,046 | "Gender Recognition by Voice" (Kory Becker): https://github.com/primaryobjects/voice-gender |

**Why the splits are fresh:** the original projects loaded their
train/test CSVs from an S3 bucket (`student-datasets-bucket`) that no
longer exists — every URL now returns `NoSuchBucket`. So the bundled
files were rebuilt from the same upstream datasets (the full HTRU2
file from UCI and the full `voice.csv` from GitHub) and re-split with
a stratified split matching the original sizes
(`random_state=42`). The rebuild was verified against the original
files' known totals: HTRU2 has 17,898 rows with 1,639 pulsars
(11,991 + 5,907; 1,113 + 526 in the original split), and the voice
file has 3,168 rows, 1,584 per class (2,122 + 1,046). The exact
original row assignments are unrecoverable, so the re-run numbers
above are from the new split — but they match the original saved
results closely (see each section), which is the point of the check.

To reproduce the bundled files from the upstream sources:

```bash
python scripts/download_data.py
```

That script downloads both datasets, asserts the row and class
counts above, and writes the same stratified splits. (The voice
labels are encoded as `0` = male, `1` = female, matching the
original project files.)

## What changed when packaging (Dec 2026)

- Removed coursework boilerplate (submission instructions,
  step-by-step requirement checklists, divider cells, dead image
  links) and rewrote the introductions and interpretations as
  standalone write-ups.
- Data now loads from the bundled `data/` CSVs instead of the dead
  S3 URLs.
- Fixed a real bug in the pulsar notebook: the test-set
  missing-value check incremented the *train* counter instead of its
  own, so it never actually checked the test set. Both checks are now
  vectorised (`isnull().sum()`).
- Feature/target split is by column name now instead of positional
  `iloc`, so it survives column reordering.
- Added `random_state=42` to the voice Random Forest. The original
  project set no seed, so its forest differed slightly on every run;
  the model and hyperparameters are otherwise unchanged.
- Added a feature-importance plot to each notebook (new analysis, not
  in the originals).

## Repo layout

```
applied-ml-classification/
├── README.md
├── LICENSE
├── requirements.txt
├── data/                          # bundled train/test CSVs (see above)
│   ├── pulsar-star-prediction-train.csv
│   ├── pulsar-star-prediction-test.csv
│   ├── gender-voice-train.csv
│   └── gender-voice-test.csv
├── pulsar_star_prediction/
│   ├── pulsar_star_prediction.ipynb
│   └── train_pulsar.py           # same pipeline as a script
├── gender_voice_classification/
│   ├── gender_voice_classification.ipynb
│   └── train_voice.py            # same pipeline as a script
└── scripts/
    └── download_data.py          # rebuild data/ from the upstream sources
```
