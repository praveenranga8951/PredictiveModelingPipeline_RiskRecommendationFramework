"""Strict, machine-readable data quality controls."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "application_id",
    "age",
    "annual_income",
    "debt_to_income",
    "credit_utilization",
    "late_payments_12m",
    "account_tenure_months",
    "transaction_velocity_24h",
    "cross_border_ratio",
    "prior_alerts",
    "pep_flag",
    "high_risk_country",
    "declared_funds_source",
    "application_channel",
    "region",
    "compliance_note",
]


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}


def validate_dataframe(frame: pd.DataFrame, require_target: bool = True) -> dict[str, Any]:
    """Validate schema, uniqueness, completeness, ranges, and target integrity."""
    required = REQUIRED_COLUMNS + (["high_risk"] if require_target else [])
    missing_columns = sorted(set(required) - set(frame.columns))
    checks = [
        _check("required_columns", not missing_columns, f"missing={missing_columns}"),
        _check("non_empty_dataset", len(frame) > 0, f"rows={len(frame)}"),
    ]
    if missing_columns:
        return _report(frame, checks)

    duplicate_count = int(frame["application_id"].duplicated().sum())
    missing_required = int(frame[required].isna().sum().sum())
    checks.extend(
        [
            _check("unique_application_id", duplicate_count == 0, f"duplicates={duplicate_count}"),
            _check("required_field_completeness", missing_required == 0, f"missing={missing_required}"),
            _check("age_range", frame["age"].between(18, 100).all(), "expected=[18, 100]"),
            _check(
                "annual_income_range",
                frame["annual_income"].between(0, 10_000_000).all(),
                "expected=[0, 10000000]",
            ),
            _check(
                "debt_to_income_range",
                frame["debt_to_income"].between(0, 1).all(),
                "expected=[0, 1]",
            ),
            _check(
                "credit_utilization_range",
                frame["credit_utilization"].between(0, 1).all(),
                "expected=[0, 1]",
            ),
            _check(
                "cross_border_ratio_range",
                frame["cross_border_ratio"].between(0, 1).all(),
                "expected=[0, 1]",
            ),
            _check(
                "binary_flags",
                frame[["pep_flag", "high_risk_country"]].isin([0, 1]).all().all(),
                "expected={0, 1}",
            ),
        ]
    )
    if require_target:
        checks.append(
            _check("binary_target", frame["high_risk"].isin([0, 1]).all(), "expected={0, 1}")
        )
    return _report(frame, checks)


def _report(frame: pd.DataFrame, checks: list[dict[str, Any]]) -> dict[str, Any]:
    passed = all(item["status"] == "PASS" for item in checks)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "checks_passed": sum(item["status"] == "PASS" for item in checks),
        "checks_total": len(checks),
        "checks": checks,
    }


def assert_valid(report: dict[str, Any]) -> None:
    """Fail fast when a quality gate does not pass."""
    if report["status"] != "PASS":
        failures = [x for x in report["checks"] if x["status"] == "FAIL"]
        raise ValueError(f"Data quality gate failed: {failures}")
