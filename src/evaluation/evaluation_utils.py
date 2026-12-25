"""Shared metric and artifact helpers for model evaluation scripts."""

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def calculate_metrics(
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
    label_ids: Sequence[int],
    target_names: Sequence[str],
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    """Calculate all averages and class metrics over the explicit output labels."""
    if not true_labels:
        raise ValueError("Cannot evaluate an empty set of labels.")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("True and predicted label counts differ.")
    if len(label_ids) != len(target_names):
        raise ValueError("Each label ID must have exactly one target name.")

    averages = {}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels,
            predicted_labels,
            labels=label_ids,
            average=average,
            zero_division=0,
        )
        averages[average] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=label_ids,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )
    report_frame = pd.DataFrame(report).transpose()
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=label_ids,
    )
    metrics = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_precision": averages["macro"]["precision"],
        "macro_recall": averages["macro"]["recall"],
        "macro_f1": averages["macro"]["f1"],
        "weighted_precision": averages["weighted"]["precision"],
        "weighted_recall": averages["weighted"]["recall"],
        "weighted_f1": averages["weighted"]["f1"],
    }
    return metrics, report_frame, matrix


def save_evaluation_artifacts(
    output_dir: Path,
    metrics: dict[str, float],
    report_frame: pd.DataFrame,
    matrix: np.ndarray,
    target_names: Sequence[str],
    summary: dict[str, Any],
) -> None:
    """Persist the classification report, confusion matrices, and summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    report_frame.to_csv(output_dir / "classification_report.csv", index_label="class")

    matrix_frame = pd.DataFrame(
        matrix,
        index=target_names,
        columns=target_names,
    )
    matrix_frame.index.name = "actual_class"
    matrix_frame.columns.name = "predicted_class"
    matrix_frame.to_csv(output_dir / "confusion_matrix.csv")

    size = max(12, min(24, len(target_names) * 0.48))
    plt.figure(figsize=(size, size * 0.82))
    sns.heatmap(
        matrix_frame,
        cmap="Blues",
        annot=False,
        cbar=True,
        xticklabels=True,
        yticklabels=True,
    )
    plt.title(f"{summary['dataset']} confusion matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()

    summary["metrics"] = metrics
    with (output_dir / "evaluation_summary.json").open("w", encoding="utf-8") as file:
        import json

        json.dump(summary, file, indent=2)
