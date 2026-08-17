# Predictive Modeling Pipeline & Risk Recommendation Framework

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![CI](https://github.com/praveenranga8951/PredictiveModelingPipeline_RiskRecommendationFramework/actions/workflows/ci.yml/badge.svg)](https://github.com/praveenranga8951/PredictiveModelingPipeline_RiskRecommendationFramework/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, reproducible Python machine-learning project for **experimental financial risk scoring and human-review recommendations**. It compares a GLM baseline with a tuned GBM, structures domain-specific text with NLP, enforces data-quality controls, diagnoses overfitting, and produces model-governance artifacts.

> **Responsible-use notice:** the data in this repository is entirely synthetic. Scores and recommendations are demonstrations of decision support—not autonomous credit, onboarding, eligibility, AML, or enforcement decisions. Real deployment requires representative data, fairness and legal review, calibrated policy thresholds, monitoring, and accountable human oversight.

## Results from the tracked run

The deterministic demo uses 6,000 synthetic applications, a stratified 80/20 split, and seed 42.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Brier score |
|---|---:|---:|---:|---:|---:|---:|
| GLM — Logistic Regression | 86.2% | 78.4% | 66.0% | 0.717 | 0.886 | 0.105 |
| **GBM — Gradient Boosting** | **90.6%** | **94.4%** | **68.6%** | **0.794** | **0.935** | **0.081** |

- **Accuracy threshold exceeded:** 90.6% held-out accuracy versus the 87% project threshold.
- **Cross-validation stability:** 89.4% ± 0.3% five-fold validation accuracy.
- **Overfitting control:** selected GBM tuning generalization gap of 0.013.
- **Ingestion optimization:** 94.6% lower latency than the row-wise reference in the tracked local benchmark, exceeding the 30% target. Timing is hardware-dependent; correctness is checked before reporting.
- **Quality controls:** all 11 tracked schema, uniqueness, completeness, range, and target checks passed.

Machine-readable values are in [`outputs/reports/metrics.json`](outputs/reports/metrics.json) and [`outputs/reports/ingestion_benchmark.json`](outputs/reports/ingestion_benchmark.json).

![Held-out model comparison](outputs/figures/model_comparison.png)

## What the project demonstrates

- **GLM and GBM modeling:** tuned logistic regression and gradient boosting candidates.
- **Non-linear interaction detection:** manually engineered exposure interactions plus shallow boosted trees.
- **NLP structuralization:** normalized notes, TF-IDF unigrams/bigrams, and auditable domain pattern flags.
- **Leakage-safe training:** imputation, scaling, encoding, and TF-IDF fitting occur inside every CV fold.
- **Overfitting diagnosis:** train/validation gaps, five-fold stability, held-out metrics, and complexity controls.
- **SQL + Pandas ingestion:** a reproducible SQLite control environment and vectorized transformations.
- **Strict data validation:** fail-fast schema, uniqueness, completeness, range, and binary-field rules.
- **Risk recommendation framework:** score bands, workflow actions, reason codes, and human-review flags.
- **Independent-validation outputs:** model card, methodology, metrics JSON, CV results, plots, samples, and serialized champion model.

## Architecture

```mermaid
flowchart LR
    A[Synthetic CSV] --> B[SQLite / Pandas ingestion]
    B --> C{Data quality gate}
    C -->|pass| D[NLP structuralization]
    C -->|fail| X[Stop pipeline]
    D --> E[Numeric, categorical & text features]
    E --> F[Stratified train/test split]
    F --> G[GLM + CV tuning]
    F --> H[GBM + CV tuning]
    G --> I[Held-out comparison]
    H --> I
    I --> J[Champion artifact]
    J --> K[Risk bands & reason codes]
    K --> L[Human review workflow]
    I --> M[Metrics, plots & model card]
```

## Repository layout

```text
.
├── .github/workflows/ci.yml          # GitHub Actions tests and validation
├── configs/config.yaml               # Seed, paths, thresholds, and settings
├── data/
│   ├── raw/synthetic_applications.csv
│   ├── processed/modeling_dataset_sample.csv
│   └── risk_demo.db                  # Reproducible SQLite control environment
├── docs/
│   ├── DATA_DICTIONARY.md
│   ├── METHODOLOGY.md
│   └── MODEL_CARD.md
├── models/champion_model.joblib      # Pipeline + metadata bundle
├── notebooks/01_end_to_end_demo.ipynb
├── outputs/
│   ├── figures/                      # Seven validation plots
│   └── reports/                      # JSON/CSV/Markdown validation artifacts
├── scripts/
│   ├── predict.py
│   └── run_pipeline.py
├── sql/                              # Reference DDL and feature view
├── src/risk_pipeline/                # Production-style Python package
├── tests/                            # Unit and smoke tests
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/praveenranga8951/PredictiveModelingPipeline_RiskRecommendationFramework.git
cd PredictiveModelingPipeline_RiskRecommendationFramework
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the package and development tools:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 2. Reproduce the complete pipeline

```bash
python scripts/run_pipeline.py
# or, after installation:
risk-pipeline run --config configs/config.yaml
```

This command deterministically regenerates the dataset, builds SQLite, validates inputs, benchmarks preprocessing, engineers NLP/numeric features, tunes both models, evaluates the champion, saves the artifact, generates recommendations, and refreshes every report and figure.

### 3. Run tests

```bash
python -m pytest
# or
make test
```

## CLI examples

Generate a different synthetic sample:

```bash
risk-pipeline generate --rows 10000 --seed 123 --output data/raw/custom_sample.csv
```

Validate a labeled dataset:

```bash
risk-pipeline validate --input data/raw/synthetic_applications.csv
```

Score an unlabeled CSV using the persisted champion:

```bash
risk-pipeline predict \
  --input path/to/unlabeled_applications.csv \
  --output outputs/reports/new_recommendations.csv \
  --model models/champion_model.joblib
```

The inference file must contain the fields listed in [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md), except `high_risk`.

## Modeling design

### Shared preprocessing

Numeric fields use median imputation and standardization. Categoricals use most-frequent imputation and one-hot encoding. Compliance notes are normalized and transformed into:

1. domain pattern indicators for sanctions, adverse media, complex ownership, urgency, cash intensity, PEP mentions, source verification, and incomplete documentation;
2. note word count; and
3. a bounded TF-IDF unigram/bigram vocabulary.

All learned transformations are inside the Scikit-learn pipeline passed to cross-validation, which prevents vocabulary and preprocessing leakage.

### Candidate models and tuning

- **GLM:** logistic regression with regularization-strength search.
- **GBM:** gradient boosting with controlled searches over estimators, learning rate, depth, and minimum leaf size.

Four-fold stratified CV selects candidate hyperparameters using ROC AUC. A separate five-fold analysis reviews champion stability, and final metrics are calculated once on the untouched 20% test partition.

### Recommendation policy

| Predicted probability | Band | Suggested workflow |
|---:|---|---|
| `< 0.35` | LOW | Standard controls and routine monitoring |
| `0.35–<0.60` | MEDIUM | Supporting evidence and enhanced monitoring |
| `0.60–<0.80` | HIGH | Senior compliance analyst review |
| `≥ 0.80` | CRITICAL | Pause automated processing and escalate for enhanced due diligence |

Reason codes come from reviewable source-field rules. They support the model score but are not causal explanations. See [`src/risk_pipeline/recommendation.py`](src/risk_pipeline/recommendation.py).

## Validation outputs

| Artifact | Purpose |
|---|---|
| [`metrics.json`](outputs/reports/metrics.json) | Held-out metrics, CV summary, runtime, and governance metadata |
| [`cross_validation.csv`](outputs/reports/cross_validation.csv) | Fold-level train and validation results |
| [`data_quality_report.json`](outputs/reports/data_quality_report.json) | Machine-readable control results |
| [`ingestion_benchmark.json`](outputs/reports/ingestion_benchmark.json) | Row-wise vs vectorized timing and correctness check |
| [`recommendations_sample.csv`](outputs/reports/recommendations_sample.csv) | Scores, bands, actions, reasons, and review flags |
| [`MODEL_CARD.md`](docs/MODEL_CARD.md) | Intended use, limitations, metrics, and monitoring guidance |

### Diagnostic gallery

| ROC and precision–recall | Feature drivers |
|---|---|
| ![ROC and PR](outputs/figures/roc_pr_curves.png) | ![Feature importance](outputs/figures/feature_importance.png) |

| Cross-validation stability | Calibration |
|---|---|
| ![CV stability](outputs/figures/cv_stability.png) | ![Calibration](outputs/figures/calibration_curve.png) |

| Confusion matrix | Score separation |
|---|---|
| ![Confusion matrix](outputs/figures/confusion_matrix.png) | ![Risk distribution](outputs/figures/risk_distribution.png) |

## Reproducibility notes

- Synthetic generation, splitting, CV shuffling, and estimators use fixed seeds.
- Tracked metrics were produced with Python 3.13.14 and Scikit-learn 1.6.1.
- Model metrics should be stable across compatible environments; benchmark timings vary by machine.
- The generated timestamp and latency benchmark naturally change on rerun.

## Further documentation

- [Model card](docs/MODEL_CARD.md)
- [Methodology and independent validation guide](docs/METHODOLOGY.md)
- [Data dictionary](docs/DATA_DICTIONARY.md)

## License

Released under the [MIT License](LICENSE).
