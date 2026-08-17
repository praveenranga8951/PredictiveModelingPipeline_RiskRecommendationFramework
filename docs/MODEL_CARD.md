# Model Card — Risk Recommendation Framework

## 1. Model details

| Item | Value |
|---|---|
| Version | 1.0.0 |
| Champion | Gradient Boosting Classifier (GBM) |
| Challenger | Logistic Regression (GLM) |
| Intended role | Experimental decision support for financial compliance review |
| Training data | 6,000 deterministic synthetic applications (seed 42) |
| Target | `high_risk` (binary, synthetically generated) |
| Classification threshold | 0.50 |
| Selection metric | Held-out ROC AUC |
| Artifact | `models/champion_model.joblib` |

## 2. Intended use

The pipeline demonstrates model development controls: SQL/Pandas ingestion, schema validation,
text structuralization, non-linear interaction detection, cross-validation, hyperparameter
search, overfitting diagnostics, model comparison, and reason-coded recommendations.

It is **not** validated for real customers and must not be used as the sole basis for credit,
eligibility, account onboarding, anti-money-laundering, or enforcement decisions. Human review,
legal review, representative data, fairness testing, monitoring, and local policy approval are
required before any real use.

## 3. Tracked-run performance

Test set: 1,200 stratified held-out records; synthetic high-risk prevalence: 26.5%.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Avg. precision | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLM Logistic Regression | 0.862 | 0.784 | 0.660 | 0.717 | 0.886 | 0.801 | 0.105 |
| **GBM Gradient Boosting** | **0.906** | **0.944** | **0.686** | **0.794** | **0.935** | **0.901** | **0.081** |

Five-fold validation accuracy was **0.894 ± 0.003** and validation ROC AUC was
**0.939 ± 0.009**. The selected GBM's tuning generalization gap was 0.013. Machine-readable
results live in [`outputs/reports/metrics.json`](../outputs/reports/metrics.json).

## 4. Inputs and feature families

- Applicant/account numeric fields: age, income, debt-to-income, utilization, late payments,
  tenure, transaction velocity, cross-border ratio, alerts, PEP and geography indicators.
- Categoricals: declared source of funds, channel, and region.
- Engineered interactions: log-income, utilization × DTI, and velocity per tenure.
- NLP: normalized compliance narrative, TF-IDF unigrams/bigrams, and auditable pattern flags for
  sanctions, adverse media, shell-company language, urgency, cash intensity, PEP mentions,
  source verification, and incomplete documentation.

## 5. Validation strategy

1. Deterministic train/test split with target stratification.
2. Four-fold CV inside hyperparameter search on training data only.
3. Separate five-fold stability analysis for the selected pipeline.
4. Held-out model comparison across accuracy, precision, recall, F1, ROC AUC, average precision,
   and Brier score.
5. Calibration curve, confusion matrix, probability-separation plot, and train/validation gap.
6. Preprocessing is fitted inside each CV fold through a Scikit-learn `Pipeline`, preventing
   vocabulary, imputation, scaling, and encoding leakage.

## 6. Limitations and risks

- Synthetic data cannot establish production performance, fairness, or regulatory compliance.
- Pattern matching can miss implicit, multilingual, misspelled, or novel risk language.
- The operating threshold is illustrative and is not optimized against real review costs.
- Recall is lower than precision at the tracked threshold; high-risk cases can be missed.
- Model quality may degrade as customer behavior, policy, data capture, or text changes.
- Reason codes are deterministic supporting signals, not causal explanations.

## 7. Monitoring recommendations

For a production adaptation, monitor schema failures, missingness, feature drift, score drift,
calibration, precision/recall by relevant review cohorts, alert volume, override rate, delayed
labels, and stability of reason-code frequencies. Establish approved retraining triggers and a
champion/challenger rollback plan.
