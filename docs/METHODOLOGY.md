# Methodology and Independent Validation Guide

## Objective

Estimate a binary experimental risk score and convert it into transparent, non-binding review
recommendations. The repository is designed so an independent validator can recreate every
tracked metric and image from one command.

## Data flow

1. `data_generation.py` creates deterministic, privacy-safe records with both threshold and
   interaction effects plus 3% label noise.
2. Records are written to CSV and SQLite. SQL loading provides a small controlled ingestion layer.
3. `validation.py` applies fail-fast schema, uniqueness, completeness, range, and target checks.
4. `nlp.py` normalizes compliance notes and emits reviewable pattern indicators.
5. `features.py` adds numeric interactions and a TF-IDF representation.
6. `modeling.py` splits once, tunes GLM/GBM pipelines under stratified CV, evaluates the untouched
   test partition, and performs a separate five-fold stability review.
7. `evaluation.py` renders tracked diagnostic plots.
8. `recommendation.py` converts scores to bands, actions, and human-readable reason codes.

## Candidate rationale

- **GLM / logistic regression** is an interpretable linear baseline. It tests whether standardized
  main effects and sparse text weights are sufficient.
- **GBM / gradient boosting** detects non-linear thresholds and interactions without requiring all
  combinations to be manually specified. Shallow trees, learning-rate control, minimum leaf size,
  and CV tuning constrain complexity.

## Leakage controls

All transformations that learn from data—median imputation, scaling, one-hot vocabularies, and
TF-IDF vocabularies—sit inside the model pipeline passed to `GridSearchCV` and `cross_validate`.
The held-out test partition is used only after model/hyperparameter fitting.

## Overfitting diagnostics

- CV training versus validation accuracy.
- Mean tuning train ROC AUC minus validation ROC AUC.
- Fold-to-fold standard deviation.
- Held-out ROC AUC, F1, calibration, and confusion matrix.
- Shallow GBM search space and minimum leaf-size constraints.

The tracked GBM tuning gap is 0.013 and five-fold validation accuracy standard deviation is 0.003.
These values indicate stability on the synthetic benchmark but are not proof of production
stability.

## Risk-band policy

| Probability | Band | Recommended workflow |
|---:|---|---|
| `< 0.35` | LOW | Standard controls and routine monitoring |
| `0.35–<0.60` | MEDIUM | Supporting evidence and enhanced monitoring |
| `0.60–<0.80` | HIGH | Senior compliance analyst review |
| `≥ 0.80` | CRITICAL | Pause automation and escalate for enhanced due diligence |

No recommendation is an autonomous decision. Thresholds require policy, capacity, cost, and legal
review for any real setting.

## Reproduction checklist

```bash
python -m pip install -e .
python scripts/run_pipeline.py
python -m pytest
```

Compare regenerated files under `outputs/` with the tracked artifacts. Timing values can vary by
hardware; model metrics are deterministic for the pinned seed and compatible library versions.
