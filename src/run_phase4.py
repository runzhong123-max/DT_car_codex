"""Entry point for DT_car_codex Phase 4."""

from __future__ import annotations

import pandas as pd

try:
    from .preprocess import load_data, split_data
    from .prune import evaluate_model, prune_tree
    from .tree import DecisionTreeClassifierCustom
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase4.py`
    from preprocess import load_data, split_data  # type: ignore
    from prune import evaluate_model, prune_tree  # type: ignore
    from tree import DecisionTreeClassifierCustom  # type: ignore


def main() -> None:
    """Run Phase 4: post-prune a decision tree using the validation set."""

    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    model = DecisionTreeClassifierCustom()
    model.fit(X_train, y_train)

    print("=== Phase 4: Post-Pruning on Validation Set ===")
    print("Before pruning")
    _print_model_report(model, X_train, y_train, X_val, y_val, X_test, y_test)

    prune_tree(model, X_val, y_val)

    print("After pruning")
    _print_model_report(model, X_train, y_train, X_val, y_val, X_test, y_test)



def _print_model_report(
    model: DecisionTreeClassifierCustom,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Print split metrics and tree complexity."""

    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)

    _print_metrics("Train", train_metrics)
    _print_metrics("Val", val_metrics)
    _print_metrics("Test", test_metrics)
    print(f"Tree depth: {model.get_depth()}")
    print(f"Leaf count: {model.count_leaves()}")



def _print_metrics(split_name: str, metrics: dict[str, float]) -> None:
    """Print accuracy and macro-F1 for one split."""

    print(f"{split_name} Accuracy: {metrics['accuracy']:.4f}")
    print(f"{split_name} Macro-F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
