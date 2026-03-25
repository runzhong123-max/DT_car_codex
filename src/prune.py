"""Post-pruning utilities for the custom decision tree."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

try:
    from .tree import DecisionTreeClassifierCustom, TreeNode
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase4.py`
    from tree import DecisionTreeClassifierCustom, TreeNode  # type: ignore

_ALLOWED_METRICS = {"accuracy", "macro_f1"}


def evaluate_model(
    model: DecisionTreeClassifierCustom,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    """Evaluate a fitted model with accuracy and macro-F1."""

    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y.tolist(), predictions)),
        "macro_f1": float(f1_score(y.tolist(), predictions, average="macro")),
    }



def prune_tree(
    model: DecisionTreeClassifierCustom,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    metric: str = "accuracy",
    allow_equal_prune: bool = True,
) -> None:
    """Prune a fitted tree in place using validation-set performance."""

    if model.root is None:
        raise ValueError("The tree has not been fitted yet.")
    if metric not in _ALLOWED_METRICS:
        raise ValueError(
            "Invalid pruning metric. Expected one of "
            f"{sorted(_ALLOWED_METRICS)}, but got {metric!r}."
        )

    _prune_node(model, model.root, X_val, y_val, metric, allow_equal_prune)



def _prune_node(
    model: DecisionTreeClassifierCustom,
    node: TreeNode,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    metric: str,
    allow_equal_prune: bool,
) -> None:
    """Recursively prune children before considering the current node."""

    if node.is_leaf or not node.children:
        return

    for child in list(node.children.values()):
        _prune_node(model, child, X_val, y_val, metric, allow_equal_prune)

    original_score = _get_metric_score(model, X_val, y_val, metric)

    original_is_leaf = node.is_leaf
    original_split_feature = node.split_feature
    original_children = node.children

    node.is_leaf = True
    node.split_feature = None
    node.children = {}

    pruned_score = _get_metric_score(model, X_val, y_val, metric)

    if not _should_keep_pruned(pruned_score, original_score, allow_equal_prune):
        node.is_leaf = original_is_leaf
        node.split_feature = original_split_feature
        node.children = original_children



def _get_metric_score(
    model: DecisionTreeClassifierCustom,
    X: pd.DataFrame,
    y: pd.Series,
    metric: str,
) -> float:
    """Return a single pruning score computed on the full dataset."""

    metrics = evaluate_model(model, X, y)
    return float(metrics[metric])



def _should_keep_pruned(
    pruned_score: float,
    original_score: float,
    allow_equal_prune: bool,
) -> bool:
    """Decide whether to keep the pruned node under the chosen tie strategy."""

    if allow_equal_prune:
        return pruned_score >= original_score
    return pruned_score > original_score
