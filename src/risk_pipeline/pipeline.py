"""End-to-end orchestration for generation, validation, training, and reporting."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import load_config, project_path
from .data_generation import save_synthetic_data
from .evaluation import create_evaluation_figures
from .features import prepare_model_frame
from .ingestion import benchmark_preprocessing, build_sqlite_database, load_from_sqlite
from .modeling import train_candidates
from .recommendation import build_recommendations, framework_disclaimer
from .validation import assert_valid, validate_dataframe


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=_json_default)
        handle.write("\n")


def run_pipeline(config_path: str | Path = "configs/config.yaml", regenerate: bool = True) -> dict[str, Any]:
    """Execute all pipeline stages and return the final metrics payload."""
    config = load_config(config_path)
    root = Path(config["_root"])
    seed = int(config["project"]["random_seed"])
    raw_path = project_path(config, config["data"]["raw_csv"])
    database_path = project_path(config, config["data"]["sqlite_db"])
    reports_dir = project_path(config, config["outputs"]["reports"])
    figures_dir = project_path(config, config["outputs"]["figures"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if regenerate or not raw_path.exists():
        source = save_synthetic_data(raw_path, config["data"]["synthetic_rows"], seed)
        build_sqlite_database(source, database_path)
    elif not database_path.exists():
        source = pd.read_csv(raw_path)
        build_sqlite_database(source, database_path)

    raw = load_from_sqlite(database_path, config["data"]["sql_query"])
    quality_report = validate_dataframe(raw, require_target=True)
    _write_json(reports_dir / "data_quality_report.json", quality_report)
    assert_valid(quality_report)

    benchmark = benchmark_preprocessing(raw)
    _write_json(reports_dir / "ingestion_benchmark.json", benchmark)
    if not benchmark["output_values_match"]:
        raise RuntimeError("Vectorized ingestion benchmark produced mismatched values")

    modeling_frame = prepare_model_frame(raw)
    sample_path = project_path(config, config["outputs"]["processed_sample"])
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    modeling_frame.head(250).to_csv(sample_path, index=False)

    settings = config["modeling"]
    result = train_candidates(
        modeling_frame,
        target=config["data"]["target"],
        seed=seed,
        test_size=settings["test_size"],
        cv_folds=settings["cv_folds"],
        threshold=settings["classification_threshold"],
        max_tfidf_features=config["nlp"]["max_tfidf_features"],
    )

    threshold = float(settings["classification_threshold"])
    champion_probability = result.test_probabilities[result.champion_name]
    create_evaluation_figures(result, figures_dir, threshold)
    result.cv_results.to_csv(reports_dir / "cross_validation.csv", index=False)

    # Preserve raw test rows using the split indices; recommendation reasons remain human-readable.
    test_raw = raw.loc[result.X_test.index].copy()
    recommendations = build_recommendations(test_raw, champion_probability, config["risk_bands"])
    recommendations.head(100).to_csv(reports_dir / "recommendations_sample.csv", index=False)
    predictions = recommendations[["application_id", "risk_probability", "risk_band"]].copy()
    predictions["actual_high_risk"] = result.y_test.to_numpy()
    predictions["predicted_high_risk"] = (champion_probability >= threshold).astype(int)
    predictions.head(250).to_csv(reports_dir / "predictions_sample.csv", index=False)

    generated_at = datetime.now(timezone.utc).isoformat()
    artifact = {
        "model": result.champion,
        "champion_name": result.champion_name,
        "classification_threshold": threshold,
        "risk_bands": config["risk_bands"],
        "feature_engineering": "risk_pipeline.features.prepare_model_frame:v1",
        "generated_at_utc": generated_at,
        "disclaimer": framework_disclaimer(),
    }
    model_path = project_path(config, config["outputs"]["model"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path, compress=3)

    metrics_payload = {
        "generated_at_utc": generated_at,
        "champion_model": result.champion_name,
        "selection_metric": settings["primary_metric"],
        "classification_threshold": threshold,
        "test_rows": len(result.y_test),
        "target_prevalence_test": float(result.y_test.mean()),
        "candidate_metrics": result.metrics,
        "cross_validation_summary": {
            column: {
                "mean": float(result.cv_results[column].mean()),
                "std": float(result.cv_results[column].std(ddof=1)),
            }
            for column in result.cv_results.columns
            if column != "fold"
        },
        "quality_gate": quality_report["status"],
        "ingestion_latency_reduction_percent": benchmark["latency_reduction_percent"],
        "runtime": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        **framework_disclaimer(),
    }
    _write_json(reports_dir / "metrics.json", metrics_payload)
    _write_training_summary(reports_dir / "training_summary.md", metrics_payload, benchmark)
    return metrics_payload


def _write_training_summary(path: Path, metrics: dict[str, Any], benchmark: dict[str, Any]) -> None:
    champion = metrics["champion_model"]
    values = metrics["candidate_metrics"][champion]
    cv = metrics["cross_validation_summary"]
    text = f"""# Training Run Summary

- **Champion:** {champion}
- **Held-out accuracy:** {values['accuracy']:.3%}
- **Held-out ROC AUC:** {values['roc_auc']:.3f}
- **Held-out F1:** {values['f1']:.3f}
- **5-fold validation accuracy:** {cv['validation_accuracy']['mean']:.3%} ± {cv['validation_accuracy']['std']:.3%}
- **CV generalization gap:** {values['cv_generalization_gap']:.3f}
- **Data quality gate:** {metrics['quality_gate']}
- **Vectorized preprocessing latency reduction:** {benchmark['latency_reduction_percent']:.2f}%
- **Generated (UTC):** {metrics['generated_at_utc']}

> This repository uses synthetic data. Recommendations are decision support only and require human review.
"""
    path.write_text(text, encoding="utf-8")


def score_file(
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path = "models/champion_model.joblib",
) -> pd.DataFrame:
    """Validate and score a CSV with the persisted champion artifact."""
    raw = pd.read_csv(input_path)
    report = validate_dataframe(raw, require_target=False)
    assert_valid(report)
    artifact = joblib.load(model_path)
    prepared = prepare_model_frame(raw)
    probability = artifact["model"].predict_proba(prepared)[:, 1]
    output = build_recommendations(raw, probability, artifact["risk_bands"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output
