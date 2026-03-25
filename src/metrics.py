"""Evaluation and result-export helpers for the final experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

try:
    from .tree import DecisionTreeClassifierCustom
except ImportError:  # pragma: no cover - compatibility for `python src/run_experiment.py`
    from tree import DecisionTreeClassifierCustom  # type: ignore


RESULT_COLUMNS: list[str] = [
    "setting",
    "train_accuracy",
    "train_macro_f1",
    "val_accuracy",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "depth",
    "leaves",
]



def evaluate_model(
    model: DecisionTreeClassifierCustom,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    """Evaluate a fitted model using accuracy and macro-F1."""

    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y.tolist(), predictions)),
        "macro_f1": float(f1_score(y.tolist(), predictions, average="macro")),
    }



def summarize_tree(model: DecisionTreeClassifierCustom) -> dict[str, int]:
    """Summarize tree complexity with depth and leaf count."""

    return {
        "depth": int(model.get_depth()),
        "leaves": int(model.count_leaves()),
    }



def collect_result_row(
    setting: str,
    model: DecisionTreeClassifierCustom,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Collect one complete experiment result row for a trained model."""

    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)
    tree_summary = summarize_tree(model)

    return {
        "setting": setting,
        "train_accuracy": train_metrics["accuracy"],
        "train_macro_f1": train_metrics["macro_f1"],
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "depth": tree_summary["depth"],
        "leaves": tree_summary["leaves"],
    }



def save_results_json(results: list[dict[str, Any]], output_path: Path) -> None:
    """Save experiment results as UTF-8 JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)



def save_results_csv(results: list[dict[str, Any]], output_path: Path) -> None:
    """Save experiment results as CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results, columns=RESULT_COLUMNS).to_csv(output_path, index=False, encoding="utf-8")
