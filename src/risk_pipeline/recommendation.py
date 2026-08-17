"""Transparent risk bands, reason codes, and human-review recommendations."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def risk_band(probability: float, bands: dict[str, float] | None = None) -> str:
    """Map a calibrated score to an operational risk band."""
    bands = bands or {"low": 0.35, "medium": 0.60, "high": 0.80}
    if probability >= bands["high"]:
        return "CRITICAL"
    if probability >= bands["medium"]:
        return "HIGH"
    if probability >= bands["low"]:
        return "MEDIUM"
    return "LOW"


def reason_codes(row: pd.Series) -> list[str]:
    """Generate deterministic, auditable drivers from original application fields."""
    reasons: list[str] = []
    if row.get("pep_flag", 0) == 1:
        reasons.append("PEP_INDICATOR")
    if row.get("high_risk_country", 0) == 1:
        reasons.append("HIGH_RISK_GEOGRAPHY")
    if row.get("debt_to_income", 0) > 0.50:
        reasons.append("ELEVATED_DTI")
    if row.get("credit_utilization", 0) > 0.70:
        reasons.append("HIGH_CREDIT_UTILIZATION")
    if row.get("transaction_velocity_24h", 0) > 10:
        reasons.append("HIGH_TRANSACTION_VELOCITY")
    if row.get("cross_border_ratio", 0) > 0.34:
        reasons.append("CROSS_BORDER_CONCENTRATION")
    if row.get("prior_alerts", 0) > 0:
        reasons.append("PRIOR_COMPLIANCE_ALERTS")
    note = str(row.get("compliance_note", "")).lower()
    if "sanction" in note or "screening match" in note:
        reasons.append("POTENTIAL_SCREENING_MATCH")
    if "adverse media" in note:
        reasons.append("ADVERSE_MEDIA")
    if "shell company" in note:
        reasons.append("COMPLEX_OWNERSHIP")
    return reasons[:5] or ["MODEL_PATTERN_ONLY"]


def action_for_band(band: str) -> str:
    """Return a non-binding action recommendation; humans retain decision authority."""
    return {
        "CRITICAL": "Pause automated processing; escalate for enhanced due diligence.",
        "HIGH": "Route to senior compliance analyst for manual review.",
        "MEDIUM": "Request supporting evidence and apply enhanced monitoring.",
        "LOW": "Continue standard controls and routine monitoring.",
    }[band]


def build_recommendations(
    raw_rows: pd.DataFrame,
    probabilities: np.ndarray,
    bands: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Create one recommendation record per scored application."""
    result = []
    for (_, row), probability in zip(raw_rows.iterrows(), probabilities):
        band = risk_band(float(probability), bands)
        result.append(
            {
                "application_id": row["application_id"],
                "risk_probability": round(float(probability), 6),
                "risk_band": band,
                "recommended_action": action_for_band(band),
                "reason_codes": "|".join(reason_codes(row)),
                "human_review_required": band in {"HIGH", "CRITICAL"},
            }
        )
    return pd.DataFrame(result)


def framework_disclaimer() -> dict[str, Any]:
    return {
        "decision_status": "decision_support_only",
        "disclaimer": (
            "Recommendations are experimental and must not be used as the sole basis for "
            "credit, eligibility, onboarding, or compliance decisions. Human review is required."
        ),
    }
