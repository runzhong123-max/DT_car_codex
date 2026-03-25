"""Entry point for DT_car_codex Phase 2."""

from __future__ import annotations

try:
    from .preprocess import load_data, split_data
    from .tree_metrics import best_split_feature
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase2.py`
    from preprocess import load_data, split_data  # type: ignore
    from tree_metrics import best_split_feature  # type: ignore


def main() -> None:
    """Run Phase 2: evaluate training features with gain ratio."""

    df = load_data()
    X_train, _, _, y_train, _, _ = split_data(df)

    best_feature, evaluation_df = best_split_feature(X_train, y_train)

    print("=== Phase 2: Feature Evaluation with Gain Ratio ===")
    print(evaluation_df.to_string(index=False))
    print(f"Best split feature: {best_feature}")


if __name__ == "__main__":
    main()
