import pandas as pd

from risk_pipeline.data_generation import generate_synthetic_data


def test_generation_is_reproducible_and_nontrivial():
    first = generate_synthetic_data(rows=300, seed=7)
    second = generate_synthetic_data(rows=300, seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert first["application_id"].is_unique
    assert 0.15 < first["high_risk"].mean() < 0.40
    assert first["compliance_note"].str.len().min() > 20
