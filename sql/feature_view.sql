-- Example SQL-side feature view. NLP features remain in Python for versioned text processing.
CREATE VIEW IF NOT EXISTS application_feature_view AS
SELECT
    *,
    annual_income / 1000.0 AS annual_income_thousands,
    debt_to_income * credit_utilization AS utilization_dti_interaction,
    transaction_velocity_24h / (1.0 + account_tenure_months) AS velocity_per_tenure,
    CASE WHEN debt_to_income > 0.50 AND credit_utilization > 0.70 THEN 1 ELSE 0 END
        AS elevated_leverage_interaction
FROM applications;
