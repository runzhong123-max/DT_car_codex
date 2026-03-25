"""Entry point for DT_car_codex Phase 4.5."""

from __future__ import annotations

import pandas as pd

try:
    from .preprocess import load_data, split_data
    from .prune import evaluate_model, prune_tree
    from .tree import DecisionTreeClassifierCustom
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase45.py`
    from preprocess import load_data, split_data  # type: ignore
    from prune import evaluate_model, prune_tree  # type: ignore
    from tree import DecisionTreeClassifierCustom  # type: ignore


PRUNING_SETTINGS: list[tuple[str, str, bool]] = [
    ("accuracy_equal", "accuracy", True),
    ("accuracy_strict", "accuracy", False),
    ("macro_f1_equal", "macro_f1", True),
    ("macro_f1_strict", "macro_f1", False),
]



def main() -> None:
    """Run Phase 4.5: compare multiple post-pruning strategies."""

    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    baseline_model = DecisionTreeClassifierCustom()
    baseline_model.fit(X_train, y_train)
    baseline_result = _collect_result(
        "unpruned",
        baseline_model,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )

    results: list[dict[str, float | int | str]] = [baseline_result]

    for setting_name, metric, allow_equal_prune in PRUNING_SETTINGS:
        model = DecisionTreeClassifierCustom()
        model.fit(X_train, y_train)
        prune_tree(
            model,
            X_val,
            y_val,
            metric=metric,
            allow_equal_prune=allow_equal_prune,
        )
        results.append(
            _collect_result(
                setting_name,
                model,
                X_train,
                y_train,
                X_val,
                y_val,
                X_test,
                y_test,
            )
        )

    comparison_df = pd.DataFrame(
        results,
        columns=[
            "setting",
            "train_accuracy",
            "train_macro_f1",
            "val_accuracy",
            "val_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "depth",
            "leaves",
        ],
    )

    print("=== Phase 4.5: Pruning Criteria Comparison ===")
    print("Baseline unpruned result")
    print(comparison_df[comparison_df["setting"] == "unpruned"].to_string(index=False))
    print("Pruning comparison table")
    print(comparison_df.to_string(index=False))



def _collect_result(
    setting: str,
    model: DecisionTreeClassifierCustom,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | int | str]:
    """Collect metrics and tree complexity for one model setting."""

    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)

    return {
        "setting": setting,
        "train_accuracy": train_metrics["accuracy"],
        "train_macro_f1": train_metrics["macro_f1"],
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "depth": int(model.get_depth()),
        "leaves": int(model.count_leaves()),
    }


if __name__ == "__main__":
    main()
