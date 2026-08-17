"""Model evaluation plots for validation and governance review."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

COLORS = {"navy": "#183153", "blue": "#2D7DD2", "teal": "#14B8A6", "orange": "#F59E0B"}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 180, "axes.titleweight": "bold"})


def _save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def create_evaluation_figures(result, output_dir: str | Path, threshold: float = 0.50) -> None:
    """Write the complete set of validation plots."""
    _style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Candidate comparison.
    comparison = pd.DataFrame(result.metrics).T.reset_index(names="model")
    melted = comparison.melt(
        id_vars="model", value_vars=["accuracy", "f1", "roc_auc"], var_name="metric"
    )
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(data=melted, x="metric", y="value", hue="model", palette="Blues")
    ax.set_ylim(0.65, 1.0)
    ax.set_title("Held-out Model Performance")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(title="")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    _save(output_dir / "model_comparison.png")

    champion_probability = result.test_probabilities[result.champion_name]
    predicted = (champion_probability >= threshold).astype(int)
    matrix = confusion_matrix(result.y_test, predicted)
    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    ConfusionMatrixDisplay(matrix, display_labels=["Lower risk", "High risk"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="," 
    )
    ax.set_title(f"Champion Confusion Matrix\n{result.champion_name}")
    _save(output_dir / "confusion_matrix.png")

    # ROC and precision-recall curves for both candidates.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for index, (name, probability) in enumerate(result.test_probabilities.items()):
        color = [COLORS["blue"], COLORS["teal"]][index]
        fpr, tpr, _ = roc_curve(result.y_test, probability)
        precision, recall, _ = precision_recall_curve(result.y_test, probability)
        axes[0].plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        axes[1].plot(recall, precision, lw=2, color=color, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8")
    axes[0].set(title="ROC Curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision–Recall Curve", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    _save(output_dir / "roc_pr_curves.png")

    # Feature importance / coefficient magnitude.
    preprocessor = result.champion.named_steps["preprocessor"]
    estimator = result.champion.named_steps["model"]
    names = np.asarray(preprocessor.get_feature_names_out())
    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
        label = "Relative importance"
    else:
        importance = np.abs(estimator.coef_[0])
        label = "Absolute standardized coefficient"
    top = np.argsort(importance)[-18:]
    importance_frame = pd.DataFrame({"feature": names[top], "importance": importance[top]}).sort_values(
        "importance"
    )
    plt.figure(figsize=(9, 7))
    ax = sns.barplot(data=importance_frame, x="importance", y="feature", color=COLORS["blue"])
    ax.set_title(f"Top Champion Model Drivers\n{result.champion_name}")
    ax.set_xlabel(label)
    ax.set_ylabel("")
    _save(output_dir / "feature_importance.png")

    # Calibration.
    observed, predicted_bins = calibration_curve(
        result.y_test, champion_probability, n_bins=10, strategy="quantile"
    )
    plt.figure(figsize=(6.5, 5.5))
    plt.plot([0, 1], [0, 1], "--", color="#94A3B8", label="Perfect calibration")
    plt.plot(predicted_bins, observed, marker="o", lw=2, color=COLORS["blue"], label="Champion")
    plt.title("Probability Calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed event rate")
    plt.legend()
    _save(output_dir / "calibration_curve.png")

    # Cross-validation stability.
    cv_long = result.cv_results.melt(
        id_vars="fold",
        value_vars=["train_accuracy", "validation_accuracy", "validation_roc_auc"],
        var_name="metric",
        value_name="score",
    )
    plt.figure(figsize=(9, 5))
    ax = sns.lineplot(data=cv_long, x="fold", y="score", hue="metric", marker="o", palette="Set2")
    ax.set_ylim(0.70, 1.0)
    ax.set_title("Cross-validation Stability & Overfitting Check")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Score")
    ax.legend(title="")
    _save(output_dir / "cv_stability.png")

    # Probability distribution by observed class.
    plot_frame = pd.DataFrame(
        {
            "Predicted risk probability": champion_probability,
            "Observed class": result.y_test.map({0: "Lower risk", 1: "High risk"}).to_numpy(),
        }
    )
    plt.figure(figsize=(9, 5))
    ax = sns.histplot(
        data=plot_frame,
        x="Predicted risk probability",
        hue="Observed class",
        bins=25,
        stat="density",
        common_norm=False,
        element="step",
        palette=[COLORS["teal"], COLORS["orange"]],
        alpha=0.35,
    )
    ax.axvline(threshold, color=COLORS["navy"], ls="--", label=f"Threshold = {threshold:.2f}")
    ax.set_title("Risk Score Separation")
    _save(output_dir / "risk_distribution.png")
