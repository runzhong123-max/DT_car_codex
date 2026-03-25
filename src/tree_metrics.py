"""Core decision-tree metrics for discrete features in Phase 2."""

from __future__ import annotations

import math

import pandas as pd


def entropy(y: pd.Series) -> float:
    """Compute the entropy of a label series using base-2 logarithm."""

    if y.empty:
        return 0.0

    probabilities = y.value_counts(normalize=True, dropna=False)
    entropy_value = 0.0

    for probability in probabilities:
        if probability > 0:
            entropy_value -= float(probability) * math.log2(float(probability))

    return float(entropy_value)


def conditional_entropy(X_col: pd.Series, y: pd.Series) -> float:
    """Compute the conditional entropy H(y | X_col) for a discrete feature."""

    if X_col.empty or y.empty:
        return 0.0

    total_samples = len(X_col)
    conditional_entropy_value = 0.0

    for feature_value in X_col.drop_duplicates():
        mask = X_col == feature_value
        subset_y = y[mask]
        weight = len(subset_y) / total_samples
        conditional_entropy_value += weight * entropy(subset_y)

    return float(conditional_entropy_value)


def information_gain(X_col: pd.Series, y: pd.Series) -> float:
    """Compute the information gain of splitting y by a discrete feature."""

    gain = entropy(y) - conditional_entropy(X_col, y)
    return float(gain)


def intrinsic_value(X_col: pd.Series) -> float:
    """Compute the intrinsic value (split information) of a discrete feature."""

    if X_col.empty:
        return 0.0

    probabilities = X_col.value_counts(normalize=True, dropna=False)
    intrinsic_value_score = 0.0

    for probability in probabilities:
        if probability > 0:
            intrinsic_value_score -= float(probability) * math.log2(float(probability))

    return float(intrinsic_value_score)


def gain_ratio(X_col: pd.Series, y: pd.Series) -> float:
    """Compute the gain ratio for a discrete feature."""

    split_info = intrinsic_value(X_col)
    if split_info == 0.0:
        return 0.0

    ratio = information_gain(X_col, y) / split_info
    return float(ratio)


def evaluate_features(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Evaluate all candidate features using information gain and gain ratio."""

    rows: list[dict[str, float | str]] = []

    for feature in X.columns:
        x_col = X[feature]
        info_gain = information_gain(x_col, y)
        split_info = intrinsic_value(x_col)
        ratio = gain_ratio(x_col, y)

        rows.append(
            {
                "feature": feature,
                "information_gain": float(info_gain),
                "intrinsic_value": float(split_info),
                "gain_ratio": float(ratio),
            }
        )

    evaluation_df = pd.DataFrame(
        rows,
        columns=["feature", "information_gain", "intrinsic_value", "gain_ratio"],
    )

    if evaluation_df.empty:
        return evaluation_df

    return (
        evaluation_df.sort_values(
            by=["gain_ratio", "information_gain", "feature"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )


def best_split_feature(X: pd.DataFrame, y: pd.Series) -> tuple[str, pd.DataFrame]:
    """Return the best split feature under gain ratio and the full evaluation table."""

    if X.shape[1] == 0:
        raise ValueError("Input feature DataFrame X has no columns to evaluate.")

    evaluation_df = evaluate_features(X, y)
    best_feature = str(evaluation_df.iloc[0]["feature"])

    return best_feature, evaluation_df
