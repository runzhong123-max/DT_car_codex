"""Unpruned discrete decision tree classifier for Phase 3."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

try:
    from .tree_metrics import best_split_feature
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase3.py`
    from tree_metrics import best_split_feature  # type: ignore


@dataclass
class TreeNode:
    """A node in the discrete decision tree."""

    is_leaf: bool
    prediction: str
    split_feature: str | None
    children: dict[str, "TreeNode"] = field(default_factory=dict)
    depth: int = 0
    n_samples: int = 0


class DecisionTreeClassifierCustom:
    """A teaching-oriented unpruned decision tree for discrete features."""

    def __init__(
        self,
        min_samples_split: int = 2,
        min_gain_ratio: float = 1e-9,
        max_depth: int | None = None,
    ) -> None:
        self.min_samples_split = min_samples_split
        self.min_gain_ratio = min_gain_ratio
        self.max_depth = max_depth
        self.root: TreeNode | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the decision tree to the training data."""

        if X.empty:
            raise ValueError("Training feature DataFrame X must not be empty.")
        if y.empty:
            raise ValueError("Training label Series y must not be empty.")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")

        available_features = list(X.columns)
        self.root = self._build_tree(X, y, depth=0, available_features=available_features)

    def predict_one(self, row: pd.Series) -> str:
        """Predict the class label for a single sample."""

        if self.root is None:
            raise ValueError("The tree has not been fitted yet.")

        node = self.root
        while not node.is_leaf:
            if node.split_feature is None:
                return node.prediction

            feature_value = str(row[node.split_feature])
            child = node.children.get(feature_value)
            if child is None:
                return node.prediction

            node = child

        return node.prediction

    def predict(self, X: pd.DataFrame) -> list[str]:
        """Predict class labels for all rows in X."""

        return [self.predict_one(row) for _, row in X.iterrows()]

    def get_depth(self) -> int:
        """Return the maximum depth of the fitted tree."""

        if self.root is None:
            raise ValueError("The tree has not been fitted yet.")

        return self._get_depth(self.root)

    def count_leaves(self) -> int:
        """Return the number of leaf nodes in the fitted tree."""

        if self.root is None:
            raise ValueError("The tree has not been fitted yet.")

        return self._count_leaves(self.root)

    def _build_tree(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        depth: int,
        available_features: list[str],
    ) -> TreeNode:
        """Recursively build an unpruned tree with discrete multi-way splits."""

        majority_class = self._majority_class(y)
        node = TreeNode(
            is_leaf=False,
            prediction=majority_class,
            split_feature=None,
            depth=depth,
            n_samples=int(len(y)),
        )

        if y.nunique(dropna=False) == 1:
            node.is_leaf = True
            return node

        if not available_features:
            node.is_leaf = True
            return node

        if len(y) < self.min_samples_split:
            node.is_leaf = True
            return node

        if self.max_depth is not None and depth >= self.max_depth:
            node.is_leaf = True
            return node

        candidate_X = X[available_features]
        split_feature, evaluation_df = best_split_feature(candidate_X, y)
        best_gain_ratio = float(evaluation_df.iloc[0]["gain_ratio"])

        if best_gain_ratio < self.min_gain_ratio:
            node.is_leaf = True
            return node

        node.split_feature = split_feature
        remaining_features = [feature for feature in available_features if feature != split_feature]

        for feature_value in sorted(X[split_feature].dropna().unique().tolist()):
            child_mask = X[split_feature] == feature_value
            child_X = X.loc[child_mask, remaining_features].reset_index(drop=True)
            child_y = y.loc[child_mask].reset_index(drop=True)

            if child_y.empty:
                node.children[str(feature_value)] = TreeNode(
                    is_leaf=True,
                    prediction=majority_class,
                    split_feature=None,
                    depth=depth + 1,
                    n_samples=0,
                )
                continue

            node.children[str(feature_value)] = self._build_tree(
                child_X,
                child_y,
                depth=depth + 1,
                available_features=remaining_features,
            )

        if not node.children:
            node.is_leaf = True
            node.split_feature = None

        return node

    def _majority_class(self, y: pd.Series) -> str:
        """Return the majority class label with stable tie-breaking."""

        class_counts = y.value_counts(dropna=False)
        max_count = int(class_counts.max())
        candidates = sorted(str(label) for label, count in class_counts.items() if int(count) == max_count)
        return candidates[0]

    def _get_depth(self, node: TreeNode) -> int:
        """Recursively compute the maximum depth from the current node."""

        if node.is_leaf or not node.children:
            return node.depth

        return max(self._get_depth(child) for child in node.children.values())

    def _count_leaves(self, node: TreeNode) -> int:
        """Recursively count leaf nodes from the current node."""

        if node.is_leaf or not node.children:
            return 1

        return sum(self._count_leaves(child) for child in node.children.values())
