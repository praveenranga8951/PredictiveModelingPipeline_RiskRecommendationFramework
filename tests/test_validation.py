from risk_pipeline.data_generation import generate_synthetic_data
from risk_pipeline.validation import validate_dataframe


def test_valid_frame_passes_all_quality_gates():
    report = validate_dataframe(generate_synthetic_data(rows=100, seed=11))
    assert report["status"] == "PASS"
    assert report["checks_passed"] == report["checks_total"]


def test_duplicate_id_and_invalid_ratio_fail():
    frame = generate_synthetic_data(rows=30, seed=11)
    frame.loc[1, "application_id"] = frame.loc[0, "application_id"]
    frame.loc[2, "debt_to_income"] = 1.5
    report = validate_dataframe(frame)
    failures = {item["check"] for item in report["checks"] if item["status"] == "FAIL"}
    assert report["status"] == "FAIL"
    assert {"unique_application_id", "debt_to_income_range"} <= failures
