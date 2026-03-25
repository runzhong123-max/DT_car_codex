"""Entry point for DT_car_codex Phase 3."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score

try:
    from .preprocess import load_data, split_data
    from .tree import DecisionTreeClassifierCustom
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase3.py`
    from preprocess import load_data, split_data  # type: ignore
    from tree import DecisionTreeClassifierCustom  # type: ignore


def main() -> None:
    """Run Phase 3: train and evaluate an unpruned decision tree."""

    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    model = DecisionTreeClassifierCustom()
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)
    test_predictions = model.predict(X_test)

    print("=== Phase 3: Unpruned Decision Tree Training ===")
    _print_metrics("Train", y_train.tolist(), train_predictions)
    _print_metrics("Val", y_val.tolist(), val_predictions)
    _print_metrics("Test", y_test.tolist(), test_predictions)
    print(f"Tree depth: {model.get_depth()}")
    print(f"Leaf count: {model.count_leaves()}")


def _print_metrics(split_name: str, y_true: list[str], y_pred: list[str]) -> None:
    """Print accuracy and macro-F1 for one dataset split."""

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"{split_name} Accuracy: {accuracy:.4f}")
    print(f"{split_name} Macro-F1: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
