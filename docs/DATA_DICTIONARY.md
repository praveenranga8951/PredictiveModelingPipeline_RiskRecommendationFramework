# Data Dictionary

All records are synthetic and contain no personal information.

| Column | Type | Description / control |
|---|---|---|
| `application_id` | string | Unique synthetic identifier |
| `age` | integer | Applicant age; accepted range 18–100 |
| `annual_income` | float | Simulated annual income; non-negative |
| `debt_to_income` | float | Debt-to-income ratio; range 0–1 |
| `credit_utilization` | float | Credit utilization ratio; range 0–1 |
| `late_payments_12m` | integer | Late-payment count over 12 months |
| `account_tenure_months` | integer | Relationship duration in months |
| `transaction_velocity_24h` | float | Simulated 24-hour activity velocity |
| `cross_border_ratio` | float | Cross-border share; range 0–1 |
| `prior_alerts` | integer | Previous synthetic compliance alerts |
| `pep_flag` | binary | Politically exposed person indicator |
| `high_risk_country` | binary | Synthetic geography risk indicator |
| `declared_funds_source` | category | Salary, business, investments, inheritance, or cash business |
| `application_channel` | category | Web, mobile, branch, or partner |
| `region` | category | Broad synthetic region |
| `compliance_note` | text | Generated domain narrative used by the NLP stage |
| `high_risk` | binary | Synthetic modeling target; omitted for inference inputs |

Derived fields are documented in `src/risk_pipeline/features.py`. A 250-row processed sample is
tracked at `data/processed/modeling_dataset_sample.csv`.
