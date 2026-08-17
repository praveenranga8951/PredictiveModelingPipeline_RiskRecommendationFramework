import numpy as np

from risk_pipeline.data_generation import generate_synthetic_data
from risk_pipeline.recommendation import build_recommendations, risk_band


def test_band_boundaries_are_deterministic():
    assert risk_band(0.10) == "LOW"
    assert risk_band(0.35) == "MEDIUM"
    assert risk_band(0.60) == "HIGH"
    assert risk_band(0.80) == "CRITICAL"


def test_recommendation_contains_action_reason_and_review_flag():
    frame = generate_synthetic_data(rows=2, seed=3)
    frame.loc[0, "pep_flag"] = 1
    result = build_recommendations(frame, np.array([0.91, 0.10]))
    assert result.loc[0, "risk_band"] == "CRITICAL"
    assert result.loc[0, "human_review_required"]
    assert "PEP_INDICATOR" in result.loc[0, "reason_codes"]
    assert result.loc[1, "risk_band"] == "LOW"
