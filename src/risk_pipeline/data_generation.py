"""Deterministic synthetic financial-compliance application data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def generate_synthetic_data(rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Create a privacy-safe dataset with linear and non-linear risk relationships.

    The target is simulated from domain-inspired signals and controlled random noise.
    It is intended only for demonstrating the engineering and validation workflow.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(41, 13, rows).round(), 18, 85).astype(int)
    income = np.clip(rng.lognormal(np.log(72000), 0.58, rows), 15000, 500000).round(2)
    dti = np.clip(rng.beta(2.1, 3.2, rows), 0.01, 0.95)
    utilization = np.clip(rng.beta(2.0, 2.5, rows), 0.0, 1.0)
    late_payments = np.clip(rng.poisson(0.75, rows), 0, 8)
    tenure = rng.integers(2, 241, rows)
    velocity = np.clip(rng.lognormal(np.log(4.5), 0.68, rows), 0.2, 40).round(2)
    cross_border = np.clip(rng.beta(1.25, 5.0, rows), 0.0, 0.95)
    prior_alerts = np.clip(rng.poisson(0.42, rows), 0, 5)
    pep = rng.binomial(1, 0.055, rows)
    high_risk_country = rng.binomial(1, 0.095, rows)
    source = rng.choice(
        ["salary", "business_revenue", "investments", "inheritance", "cash_business"],
        size=rows,
        p=[0.48, 0.25, 0.12, 0.08, 0.07],
    )
    channel = rng.choice(["web", "mobile", "branch", "partner"], rows, p=[0.35, 0.38, 0.18, 0.09])
    region = rng.choice(["north", "south", "east", "west", "central"], rows)

    sanction = rng.binomial(1, 0.045, rows)
    adverse = rng.binomial(1, 0.09, rows)
    shell = rng.binomial(1, 0.05, rows)
    urgent = rng.binomial(1, 0.12, rows)
    verified = rng.binomial(1, 0.62, rows)
    cash_intensive = ((source == "cash_business") | (rng.random(rows) < 0.04)).astype(int)

    notes: list[str] = []
    for i in range(rows):
        pieces = [
            rng.choice(
                [
                    "Routine customer onboarding review completed.",
                    "Application submitted with standard identity documents.",
                    "Analyst reviewed stated business purpose and expected activity.",
                    "Periodic compliance assessment for a new account.",
                ]
            )
        ]
        if verified[i]:
            pieces.append(rng.choice(["Source of funds verified.", "Income evidence confirmed."]))
        else:
            pieces.append("Source documentation remains incomplete.")
        if sanction[i]:
            pieces.append("Potential sanctions screening match requires investigation.")
        if adverse[i]:
            pieces.append("Adverse media concern identified during screening.")
        if shell[i]:
            pieces.append("Ownership structure may involve a shell company.")
        if urgent[i]:
            pieces.append("Customer requested urgent processing and immediate transfer access.")
        if cash_intensive[i]:
            pieces.append("Cash intensive business activity was declared.")
        if pep[i]:
            pieces.append("Politically exposed person indicator is present.")
        notes.append(" ".join(pieces))

    # Strong but imperfect data-generating process. Interaction and threshold effects
    # are included so GBMs can add value beyond a purely linear GLM.
    interaction = ((dti > 0.52) & (utilization > 0.72)).astype(float)
    score = (
        -3.20
        + 1.45 * (dti > 0.50)
        + 1.40 * (utilization > 0.70)
        + 0.42 * late_payments
        + 0.72 * prior_alerts
        + 1.35 * high_risk_country
        + 1.70 * pep
        + 1.05 * (cross_border > 0.34)
        + 1.05 * (velocity > 10)
        + 1.75 * sanction
        + 1.15 * adverse
        + 1.25 * shell
        + 0.55 * urgent
        + 0.70 * cash_intensive
        - 1.05 * verified
        + 2.15 * interaction
        + 0.35 * ((age < 25) & (velocity > 8))
        + rng.normal(0, 0.33, rows)
    )
    probability = _sigmoid(score)
    target = (probability > float(_sigmoid(np.asarray(-0.70)))).astype(int)
    # A small amount of label noise avoids creating an unrealistically perfect benchmark.
    target = np.logical_xor(target, rng.random(rows) < 0.03).astype(int)

    return pd.DataFrame(
        {
            "application_id": [f"APP-{seed}-{i + 1:06d}" for i in range(rows)],
            "age": age,
            "annual_income": income,
            "debt_to_income": dti.round(4),
            "credit_utilization": utilization.round(4),
            "late_payments_12m": late_payments,
            "account_tenure_months": tenure,
            "transaction_velocity_24h": velocity,
            "cross_border_ratio": cross_border.round(4),
            "prior_alerts": prior_alerts,
            "pep_flag": pep,
            "high_risk_country": high_risk_country,
            "declared_funds_source": source,
            "application_channel": channel,
            "region": region,
            "compliance_note": notes,
            "high_risk": target,
        }
    )


def save_synthetic_data(path: str | Path, rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate and persist the demo dataset."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_synthetic_data(rows=rows, seed=seed)
    frame.to_csv(path, index=False)
    return frame
