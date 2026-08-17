"""GLM/GBM training, cross-validation, tuning, and champion selection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from .features import build_preprocessor


@dataclass
class TrainingResult:
    champion_name: str
    champion: Pipeline
    candidates: dict[str, Pipeline]
    metrics: dict[str, dict[str, Any]]
    cv_results: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    test_probabilities: dict[str, np.ndarray]


def _metric_set(y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
    }


def train_candidates(
    model_frame: pd.DataFrame,
    target: str = "high_risk",
    seed: int = 42,
    test_size: float = 0.20,
    cv_folds: int = 5,
    threshold: float = 0.50,
    max_tfidf_features: int = 80,
) -> TrainingResult:
    """Tune GLM and GBM candidates using stratified CV and evaluate one held-out set."""
    X = model_frame.drop(columns=[target])
    y = model_frame[target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    search_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)

    candidates = {
        "GLM Logistic Regression": (
            LogisticRegression(max_iter=2500, solver="liblinear", random_state=seed),
            {"model__C": [0.1, 0.5, 1.0, 3.0]},
        ),
        "GBM Gradient Boosting": (
            GradientBoostingClassifier(random_state=seed),
            [
                {
                    "model__n_estimators": [140],
                    "model__learning_rate": [0.05],
                    "model__max_depth": [2],
                    "model__min_samples_leaf": [14],
                },
                {
                    "model__n_estimators": [180],
                    "model__learning_rate": [0.05],
                    "model__max_depth": [3],
                    "model__min_samples_leaf": [18],
                },
                {
                    "model__n_estimators": [140],
                    "model__learning_rate": [0.08],
                    "model__max_depth": [2],
                    "model__min_samples_leaf": [20],
                },
                {
                    "model__n_estimators": [220],
                    "model__learning_rate": [0.035],
                    "model__max_depth": [3],
                    "model__min_samples_leaf": [14],
                },
            ],
        ),
    }

    fitted: dict[str, Pipeline] = {}
    all_metrics: dict[str, dict[str, Any]] = {}
    probabilities: dict[str, np.ndarray] = {}
    for name, (estimator, grid) in candidates.items():
        pipeline = Pipeline(
            [
                ("preprocessor", build_preprocessor(max_tfidf_features)),
                ("model", estimator),
            ]
        )
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring="roc_auc",
            cv=search_cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        probability = best.predict_proba(X_test)[:, 1]
        fitted[name] = best
        probabilities[name] = probability
        metrics = _metric_set(y_test, probability, threshold)
        metrics["best_cv_roc_auc"] = float(search.best_score_)
        metrics["best_params"] = search.best_params_
        metrics["cv_generalization_gap"] = float(
            search.cv_results_["mean_train_score"][search.best_index_] - search.best_score_
        )
        all_metrics[name] = metrics

    champion_name = max(all_metrics, key=lambda name: all_metrics[name]["roc_auc"])
    champion = fitted[champion_name]
    validation_cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed + 7)
    scores = cross_validate(
        champion,
        X_train,
        y_train,
        cv=validation_cv,
        scoring={
            "accuracy": "accuracy",
            "roc_auc": "roc_auc",
            "f1": "f1",
            "precision": "precision",
            "recall": "recall",
        },
        n_jobs=-1,
        return_train_score=True,
    )
    cv_frame = pd.DataFrame(
        {
            "fold": np.arange(1, cv_folds + 1),
            "train_accuracy": scores["train_accuracy"],
            "validation_accuracy": scores["test_accuracy"],
            "validation_roc_auc": scores["test_roc_auc"],
            "validation_f1": scores["test_f1"],
            "validation_precision": scores["test_precision"],
            "validation_recall": scores["test_recall"],
        }
    )
    return TrainingResult(
        champion_name=champion_name,
        champion=champion,
        candidates=fitted,
        metrics=all_metrics,
        cv_results=cv_frame,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        test_probabilities=probabilities,
    )
