-- Reference DDL for production-style ingestion. The demo builds equivalent SQLite types via Pandas.
CREATE TABLE IF NOT EXISTS applications (
    application_id             TEXT PRIMARY KEY,
    age                        INTEGER NOT NULL CHECK (age BETWEEN 18 AND 100),
    annual_income              REAL NOT NULL CHECK (annual_income >= 0),
    debt_to_income             REAL NOT NULL CHECK (debt_to_income BETWEEN 0 AND 1),
    credit_utilization         REAL NOT NULL CHECK (credit_utilization BETWEEN 0 AND 1),
    late_payments_12m          INTEGER NOT NULL CHECK (late_payments_12m >= 0),
    account_tenure_months      INTEGER NOT NULL CHECK (account_tenure_months >= 0),
    transaction_velocity_24h   REAL NOT NULL CHECK (transaction_velocity_24h >= 0),
    cross_border_ratio         REAL NOT NULL CHECK (cross_border_ratio BETWEEN 0 AND 1),
    prior_alerts               INTEGER NOT NULL CHECK (prior_alerts >= 0),
    pep_flag                   INTEGER NOT NULL CHECK (pep_flag IN (0, 1)),
    high_risk_country          INTEGER NOT NULL CHECK (high_risk_country IN (0, 1)),
    declared_funds_source      TEXT NOT NULL,
    application_channel        TEXT NOT NULL,
    region                     TEXT NOT NULL,
    compliance_note            TEXT NOT NULL,
    high_risk                  INTEGER CHECK (high_risk IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_applications_target ON applications(high_risk);
