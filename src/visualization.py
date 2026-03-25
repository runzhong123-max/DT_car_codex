"""Visualization and analysis helpers for the final experiment."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

try:
    from .tree import DecisionTreeClassifierCustom, TreeNode
except ImportError:  # pragma: no cover - compatibility for `python src/run_experiment.py`
    from tree import DecisionTreeClassifierCustom, TreeNode  # type: ignore



def save_confusion_matrix_plot(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Save a confusion matrix plot with cell values shown."""

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, interpolation="nearest")
    fig.colorbar(image, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    threshold = matrix.max() / 2 if matrix.size > 0 else 0.0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = int(matrix[row_index, column_index])
            text_color = "white" if value > threshold else "black"
            ax.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color=text_color,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)



def save_classification_report_csv(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    output_path: Path,
) -> None:
    """Save the classification report as a CSV file."""

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).transpose().to_csv(output_path, encoding="utf-8")



def summarize_tree_by_level(model: DecisionTreeClassifierCustom) -> pd.DataFrame:
    """Summarize node and leaf counts for each tree level."""

    if model.root is None:
        raise ValueError("The tree has not been fitted yet.")

    level_counts: dict[int, dict[str, int]] = defaultdict(lambda: {"node_count": 0, "leaf_count": 0})
    queue: deque[tuple[TreeNode, int]] = deque([(model.root, 0)])

    while queue:
        node, level = queue.popleft()
        level_counts[level]["node_count"] += 1
        if node.is_leaf or not node.children:
            level_counts[level]["leaf_count"] += 1
            continue

        for child in node.children.values():
            queue.append((child, level + 1))

    rows = [
        {
            "level": level,
            "node_count": counts["node_count"],
            "leaf_count": counts["leaf_count"],
        }
        for level, counts in sorted(level_counts.items())
    ]
    return pd.DataFrame(rows, columns=["level", "node_count", "leaf_count"])



def save_tree_level_summary_csv(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Save a tree level summary table as CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index=False, encoding="utf-8")



def save_tree_level_comparison_plot(
    unpruned_summary: pd.DataFrame,
    pruned_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a comparison plot for node and leaf counts by tree level."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    unpruned = unpruned_summary.rename(
        columns={
            "node_count": "unpruned_node_count",
            "leaf_count": "unpruned_leaf_count",
        }
    )
    pruned = pruned_summary.rename(
        columns={
            "node_count": "accuracy_strict_node_count",
            "leaf_count": "accuracy_strict_leaf_count",
        }
    )
    merged = pd.merge(unpruned, pruned, on="level", how="outer").fillna(0).sort_values("level")

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(merged["level"], merged["unpruned_node_count"], marker="o", label="unpruned")
    axes[0].plot(merged["level"], merged["accuracy_strict_node_count"], marker="o", label="accuracy_strict")
    axes[0].set_title("Node Count by Tree Level")
    axes[0].set_ylabel("Node count")
    axes[0].legend()

    axes[1].plot(merged["level"], merged["unpruned_leaf_count"], marker="o", label="unpruned")
    axes[1].plot(merged["level"], merged["accuracy_strict_leaf_count"], marker="o", label="accuracy_strict")
    axes[1].set_title("Leaf Count by Tree Level")
    axes[1].set_xlabel("Level")
    axes[1].set_ylabel("Leaf count")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
