"""CSV/SQLite ingestion and vectorized preprocessing benchmark."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def build_sqlite_database(frame: pd.DataFrame, database_path: str | Path) -> None:
    """Persist the validated source frame to a queryable SQLite control environment."""
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        frame.to_sql("applications", connection, if_exists="replace", index=False, chunksize=1000)
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_application_id ON applications(application_id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_high_risk ON applications(high_risk)"
        )


def load_from_sqlite(database_path: str | Path, query: str) -> pd.DataFrame:
    """Read model inputs from SQL using Pandas' database connector."""
    with sqlite3.connect(database_path) as connection:
        return pd.read_sql_query(query, connection)


def _baseline_row_transform(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in frame.iterrows():
        note = " ".join(str(row["compliance_note"]).lower().split())
        records.append(
            {
                "application_id": row["application_id"],
                "income_k": float(row["annual_income"]) / 1000.0,
                "combined_exposure": float(row["debt_to_income"])
                * float(row["credit_utilization"]),
                "note_length": len(note.split()),
            }
        )
    return pd.DataFrame(records)


def _vectorized_transform(frame: pd.DataFrame) -> pd.DataFrame:
    note = frame["compliance_note"].fillna("").astype(str).str.lower().str.split()
    return pd.DataFrame(
        {
            "application_id": frame["application_id"],
            "income_k": frame["annual_income"].astype(float).div(1000.0),
            "combined_exposure": frame["debt_to_income"].astype(float)
            * frame["credit_utilization"].astype(float),
            "note_length": note.str.len(),
        }
    )


def benchmark_preprocessing(frame: pd.DataFrame, sample_rows: int = 3000) -> dict[str, Any]:
    """Compare row iteration with vectorized Pandas operations on identical records."""
    sample = frame.head(min(sample_rows, len(frame))).copy()

    start = time.perf_counter()
    baseline = _baseline_row_transform(sample)
    baseline_seconds = time.perf_counter() - start

    start = time.perf_counter()
    optimized = _vectorized_transform(sample)
    optimized_seconds = time.perf_counter() - start

    # Correctness check is part of the performance control.
    values_match = bool(
        baseline["application_id"].equals(optimized["application_id"])
        and np.allclose(baseline["income_k"], optimized["income_k"])
        and np.allclose(baseline["combined_exposure"], optimized["combined_exposure"])
        and np.allclose(baseline["note_length"], optimized["note_length"])
    )
    reduction = 100.0 * (baseline_seconds - optimized_seconds) / max(baseline_seconds, 1e-12)
    return {
        "sample_rows": int(len(sample)),
        "baseline_seconds": round(baseline_seconds, 6),
        "optimized_seconds": round(optimized_seconds, 6),
        "latency_reduction_percent": round(reduction, 2),
        "meets_30_percent_target": bool(reduction >= 30.0),
        "output_values_match": values_match,
        "note": "Local timing varies by hardware; execute the pipeline to reproduce.",
    }
