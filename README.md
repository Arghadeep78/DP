# Predictive Maintenance — Two-Stage Failure Detection & Classification

A personal ML project on the AI4I 2020 Predictive Maintenance Dataset that first
**detects** whether an industrial machine will fail, then **classifies the failure
type** — so maintenance can be both triggered and targeted. It uses a leak-free
tuning pipeline and a soft-voting ensemble of four tree/boosting models.

## Why two stages?

Over 96% of samples are "No Failure", so a single multi-class model (and plain
accuracy) is misleading — a model that predicts "No Failure" every time scores
~0.97 accuracy while catching nothing. The pipeline splits the problem:

- **Stage 1 — Detector (binary):** `Failure` vs `No Failure`. Optimised for
  **recall** on failures; evaluated with recall / precision / PR-AUC, not accuracy.
- **Stage 2 — Type classifier (4-class):** trained *only on failure rows*, so it
  fights imbalance *among failure types* rather than being drowned by ~1930
  healthy samples. Predicts TWF / HDF / PWF / OSF.

At inference a row goes to Stage 1; if flagged as a failure, Stage 2 assigns the type.

`RNF` (Random Failure) is **merged into "No Failure"** — by the dataset's own
definition it is random noise with no signal in the features, so it is unlearnable
and only depresses macro-F1.

## Pipeline

1. **Feature engineering** — physically meaningful signals: `Power` (torque × rpm)
   and `temperature_difference` (process − air temp).
2. **Stratified train/test split** — the test set is carved out *before* any
   resampling, so all reported metrics are leak-free.
3. **Leak-free Optuna tuning** — 4 models (RandomForest, XGBoost, LightGBM,
   CatBoost) tuned for macro-F1 via `StratifiedKFold`, with **SMOTE applied inside
   each fold on the training portion only** (validation folds stay 100% real).
4. **Two-stage training** — per-stage SMOTE; tuned params are pulled directly from
   the Optuna studies.
5. **Honest evaluation** — per-class report, macro-F1, balanced accuracy, Stage-1
   PR-AUC, and a count + row-normalized (recall) confusion matrix. Plain accuracy is
   deliberately omitted.
6. **Threshold sweep** — documents the Stage-1 recall / precision / false-alarm
   trade-off so the operating point is chosen deliberately.
7. **SHAP explainability** — per-class attributions averaged over **all four** base
   models.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset)
— 10,000 samples, highly imbalanced.

| Class | Name | Meaning | Test samples | Handling |
|---|---|---|---|---|
| 0 | No Failure | Normal operation | 1930 | — |
| 1 | TWF | Tool Wear Failure | 9 | Stage-2 class |
| 2 | HDF | Heat Dissipation Failure | 23 | Stage-2 class |
| 3 | PWF | Power Failure | 18 | Stage-2 class |
| 4 | OSF | Overstrain Failure | 16 | Stage-2 class |
| 5 | RNF | Random Failure | 4 | merged into No Failure |

## Results

Held-out 20% test set, `THRESH = 0.50`:

| Metric | Value |
|---|---|
| Macro F1 (imbalance-aware) | ~0.75 |
| Balanced accuracy | ~0.83 |
| Stage-1 failure recall | ~0.88 |
| Stage-1 PR-AUC | ~0.91 |

Per-class recall: **HDF 1.00, PWF 1.00, OSF 0.94** are detected reliably.
**No Failure 0.99** (only ~25 false alarms across ~1930 healthy machines).
**TWF ~0.11** — a documented data limitation (see below), not a modelling bug.

SHAP confirms the model learned sensible physics: the engineered `Power` feature is
a top predictor for PWF/OSF, and `temperature_difference` dominates HDF — both
outranking the raw telemetry they were derived from.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter               # to run the notebook
```

Place the dataset at `data/ai4i2020.csv` (the notebook falls back to the repo root,
or the Kaggle input path if run on Kaggle).

> **Note:** `xgboost>=2.0` is required — older versions aren't recognized as
> classifiers by scikit-learn 1.9+, which breaks the `VotingClassifier`. Everything
> runs on CPU by default.

## Usage

```bash
jupyter notebook main.ipynb
```

Run cells **top to bottom, in order** — the tuning cell (Step 2A) populates the
Optuna studies that the training cell (Step 2B) reads from, so training will raise a
clear error if tuning hasn't run this session.

The tuning cell runs 5-fold CV × 30 trials × 4 models with SMOTE per fold, so it is
the slow step (several minutes). To speed up iteration, lower `N_TRIALS` or the fold
count. All plots (dual confusion matrix, SHAP summary, per-class SHAP) render inline.

## Project structure

```
├── data/ai4i2020.csv    # dataset (download separately)
├── main.ipynb           # full two-stage pipeline
├── requirements.txt
└── README.md
```

## Known limitations

- **TWF recall (~0.11) is a data limitation, not a bug.** In AI4I 2020, TWF is
  triggered around a tool-wear time band and overlaps almost entirely with normal
  high-wear operation, with only ~37 training samples. The in-notebook threshold
  sweep shows that lowering the Stage-1 threshold from 0.50 → 0.25 lifts TWF recall
  to only ~0.33 while tripling false alarms — there is no cheap fix. We keep
  `THRESH = 0.50` and document the trade-off.
- **RNF is intentionally not predicted** — it is random by definition, so it is
  merged into "No Failure" rather than modelled.
- **SMOTE on tiny failure classes** interpolates between near-identical points; it
  balances the classes but cannot manufacture signal that isn't in the features.

## Possible next steps

- **Per-stage hyperparameter tuning** — Stage 1 (binary) and Stage 2 (4-class) face
  different problems and may prefer different params; currently they share one tuned set.
- **Cost-sensitive threshold selection** — pick `THRESH` from an explicit
  missed-failure-vs-false-alarm cost model rather than a default.
- **A dedicated tool-wear feature** — an engineered flag around AI4I's tool-wear
  band may recover some TWF signal.

## Acknowledgements

- Dataset: Stephan Matzka, *Explainable AI for Predictive Maintenance Applications* (AI4I 2020).
- SHAP (Lundberg & Lee, 2017); Optuna (Akiba et al., 2019).
