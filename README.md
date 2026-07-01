# Multi-Class Machine Failure Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Enabled-orange.svg)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-Tuned-blueviolet.svg)](https://optuna.org/)

## Project Overview

A robust predictive maintenance pipeline designed to anticipate industrial machine failures and classify their root causes. Leveraging the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset) (characterized by a 96% class imbalance), this project implements a **two-stage detect-then-classify architecture**. 

Instead of relying on a single multi-class model prone to majority-class bias, the pipeline isolates failure detection from failure classification. This strategy achieved an **88% failure recall** and a **0.91 PR-AUC**, effectively providing actionable and targeted maintenance triggers.

## Key Technical Achievements

- **Two-Stage Architecture:** Designed a binary failure detector coupled with a multi-class failure-type classifier to circumvent overwhelming class imbalance (96% healthy vs. 4% failure).
- **Leak-Free Pipeline:** Implemented `StratifiedKFold` cross-validation where SMOTE oversampling is applied strictly to training folds, ensuring completely unbiased evaluation metrics.
- **Advanced Ensemble Learning:** Tuned a soft-voting ensemble comprising Random Forest, XGBoost, LightGBM, and CatBoost using **Optuna**, culminating in a **0.75 Macro-F1 score**.
- **Physics-Informed Feature Engineering:** Derived domain-specific features such as operational `Power` (torque × rpm) and `temperature_difference` (process − air temp), significantly boosting predictive power.
- **Model Explainability:** Integrated **SHAP** values across all four base estimators to validate that the model prioritizes physical indicators over raw telemetry data.

## Methodology

### 1. Two-Stage Modeling Strategy
- **Stage 1 (Binary Detector):** Classifies the machine state as `Failure` or `No Failure`. Optimized primarily for recall to ensure critical failures are not missed.
- **Stage 2 (4-Class Classifier):** Trained exclusively on failure samples, avoiding the noise of healthy data. Predicts specific failure modes: Tool Wear Failure (TWF), Heat Dissipation Failure (HDF), Power Failure (PWF), and Overstrain Failure (OSF).

*(Note: Random Failures (RNF) were treated as "No Failure" during modeling, as they represent unlearnable stochastic noise by the dataset's definition.)*

### 2. Hyperparameter Optimization & Resampling
The Optuna framework conducts automated hyperparameter searches. To counteract the severe minority class representation without introducing data leakage, Synthetic Minority Over-sampling Technique (SMOTE) is strictly confined to the active training fold during cross-validation. 

## Performance & Results

Model evaluation bypasses standard accuracy—which is highly misleading on this dataset—in favor of recall, PR-AUC, and balanced accuracy.

**Evaluation on 20% Holdout Test Set (Threshold = 0.50):**

| Metric | Score |
|---|---|
| **Macro F1 (Imbalance-Aware)** | ~0.75 |
| **Balanced Accuracy** | ~0.83 |
| **Stage-1 Failure Recall** | ~0.88 |
| **Stage-1 PR-AUC** | ~0.91 |

**Class-Level Recall:**
- **Heat Dissipation Failure (HDF):** 1.00
- **Power Failure (PWF):** 1.00
- **Overstrain Failure (OSF):** 0.94
- **No Failure:** 0.99 (Extremely low false alarm rate; ~25 across ~1930 instances)
- **Tool Wear Failure (TWF):** ~0.11 (Reflects dataset limitations due to overlapping time bands, actively addressed in future scope)

*Explainability insight: SHAP analysis confirms that engineered features (`Power` and `temperature_difference`) dominate model decision-making over raw sensor data.*

## Project Structure

```text
├── data/
│   └── ai4i2020.csv      # Dataset directory (download from UCI repository)
├── main.ipynb            # Jupyter Notebook containing the full ML pipeline
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

## Getting Started

### Prerequisites
- Python 3.8+
- [Jupyter Notebook / JupyterLab](https://jupyter.org/install)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/machine-failure-classification.git
   cd machine-failure-classification
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install jupyter
   ```
   > *Note: Ensure `xgboost>=2.0` is installed. Older versions are incompatible with `scikit-learn 1.9+`'s `VotingClassifier`.*

4. **Data setup:**
   Place the dataset file in the `data/` directory as `data/ai4i2020.csv`.

### Execution

Launch the Jupyter Notebook:
```bash
jupyter notebook main.ipynb
```
*Run the notebook sequentially. The Optuna tuning phase (Step 2A) must populate the studies before the training phase (Step 2B) can execute. Tuning may take several minutes.*

## Future Scope

- **Independent Stage Tuning:** Currently, both pipeline stages share a uniform set of Optuna-tuned hyperparameters. Tuning Stage 1 and Stage 2 independently could yield further performance gains.
- **Cost-Sensitive Thresholding:** Transition from a static threshold (`0.50`) to a dynamic threshold determined by a quantifiable cost matrix comparing false alarms vs. missed failures.
- **Targeted Tool-Wear Features:** Engineering a specialized feature flag corresponding to the AI4I tool-wear time bands could mitigate the inherent data limitations affecting TWF recall.

## Acknowledgements

- **Data Source:** Stephan Matzka, *Explainable AI for Predictive Maintenance Applications* (AI4I 2020).
- **Libraries:** SHAP (Lundberg & Lee, 2017) and Optuna (Akiba et al., 2019).
