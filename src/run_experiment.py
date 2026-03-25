"""Unified experiment runner for Phase 5."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

try:
    from .config import RESULTS_DIR
    from .metrics import RESULT_COLUMNS, collect_result_row, save_results_csv, save_results_json
    from .preprocess import load_data, split_data
    from .prune import prune_tree
    from .tree import DecisionTreeClassifierCustom, TreeNode
    from .visualization import (
        save_classification_report_csv,
        save_confusion_matrix_plot,
        save_tree_level_comparison_plot,
        save_tree_level_summary_csv,
        summarize_tree_by_level,
    )
except ImportError:  # pragma: no cover - compatibility for `python src/run_experiment.py`
    from config import RESULTS_DIR  # type: ignore
    from metrics import RESULT_COLUMNS, collect_result_row, save_results_csv, save_results_json  # type: ignore
    from preprocess import load_data, split_data  # type: ignore
    from prune import prune_tree  # type: ignore
    from tree import DecisionTreeClassifierCustom, TreeNode  # type: ignore
    from visualization import (  # type: ignore
        save_classification_report_csv,
        save_confusion_matrix_plot,
        save_tree_level_comparison_plot,
        save_tree_level_summary_csv,
        summarize_tree_by_level,
    )


METRICS_JSON_PATH = RESULTS_DIR / "metrics.json"
METRICS_CSV_PATH = RESULTS_DIR / "metrics.csv"
ACCURACY_PLOT_PATH = RESULTS_DIR / "accuracy_comparison.png"
MACRO_F1_PLOT_PATH = RESULTS_DIR / "macro_f1_comparison.png"
COMPLEXITY_PLOT_PATH = RESULTS_DIR / "tree_complexity_comparison.png"
UNPRUNED_TREE_PATH = RESULTS_DIR / "tree_unpruned.txt"
PRUNED_TREE_PATH = RESULTS_DIR / "tree_accuracy_strict.txt"
UNPRUNED_CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix_unpruned.png"
PRUNED_CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix_accuracy_strict.png"
UNPRUNED_CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report_unpruned.csv"
PRUNED_CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report_accuracy_strict.csv"
UNPRUNED_TREE_LEVEL_PATH = RESULTS_DIR / "tree_level_summary_unpruned.csv"
PRUNED_TREE_LEVEL_PATH = RESULTS_DIR / "tree_level_summary_accuracy_strict.csv"
TREE_LEVEL_COMPARISON_PATH = RESULTS_DIR / "tree_level_summary_comparison.png"



def main() -> None:
    """Run the final baseline-vs-pruned experiment and export outputs."""

    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    unpruned_model = DecisionTreeClassifierCustom()
    unpruned_model.fit(X_train, y_train)

    pruned_model = DecisionTreeClassifierCustom()
    pruned_model.fit(X_train, y_train)
    prune_tree(
        pruned_model,
        X_val,
        y_val,
        metric="accuracy",
        allow_equal_prune=False,
    )

    results = [
        collect_result_row(
            "unpruned",
            unpruned_model,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
        ),
        collect_result_row(
            "accuracy_strict",
            pruned_model,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
        ),
    ]

    results_df = pd.DataFrame(results, columns=RESULT_COLUMNS)

    save_results_json(results, METRICS_JSON_PATH)
    save_results_csv(results, METRICS_CSV_PATH)
    _save_accuracy_plot(results_df, ACCURACY_PLOT_PATH)
    _save_macro_f1_plot(results_df, MACRO_F1_PLOT_PATH)
    _save_tree_complexity_plot(results_df, COMPLEXITY_PLOT_PATH)
    _export_tree_summary(unpruned_model, UNPRUNED_TREE_PATH)
    _export_tree_summary(pruned_model, PRUNED_TREE_PATH)
    _save_prediction_visualizations(unpruned_model, pruned_model, X_test, y_test)

    print("=== Phase 5: Final Experiment Integration ===")
    print(results_df.to_string(index=False))
    print(f"Saved JSON results to {METRICS_JSON_PATH}")
    print(f"Saved CSV results to {METRICS_CSV_PATH}")
    print(f"Saved accuracy comparison plot to {ACCURACY_PLOT_PATH}")
    print(f"Saved macro-F1 comparison plot to {MACRO_F1_PLOT_PATH}")
    print(f"Saved tree complexity plot to {COMPLEXITY_PLOT_PATH}")
    print(f"Saved unpruned tree summary to {UNPRUNED_TREE_PATH}")
    print(f"Saved pruned tree summary to {PRUNED_TREE_PATH}")
    print(f"Saved unpruned confusion matrix to {UNPRUNED_CONFUSION_MATRIX_PATH}")
    print(f"Saved pruned confusion matrix to {PRUNED_CONFUSION_MATRIX_PATH}")
    print(f"Saved unpruned classification report to {UNPRUNED_CLASSIFICATION_REPORT_PATH}")
    print(f"Saved pruned classification report to {PRUNED_CLASSIFICATION_REPORT_PATH}")
    print(f"Saved unpruned tree level summary to {UNPRUNED_TREE_LEVEL_PATH}")
    print(f"Saved pruned tree level summary to {PRUNED_TREE_LEVEL_PATH}")
    print(f"Saved tree level comparison plot to {TREE_LEVEL_COMPARISON_PATH}")



def _save_accuracy_plot(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart for train/val/test accuracy."""

    _save_grouped_bar_chart(
        results_df,
        metric_columns=["train_accuracy", "val_accuracy", "test_accuracy"],
        title="Accuracy Comparison",
        ylabel="Accuracy",
        output_path=output_path,
    )



def _save_macro_f1_plot(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart for train/val/test macro-F1."""

    _save_grouped_bar_chart(
        results_df,
        metric_columns=["train_macro_f1", "val_macro_f1", "test_macro_f1"],
        title="Macro-F1 Comparison",
        ylabel="Macro-F1",
        output_path=output_path,
    )



def _save_tree_complexity_plot(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart for tree depth and leaf count."""

    _save_grouped_bar_chart(
        results_df,
        metric_columns=["depth", "leaves"],
        title="Tree Complexity Comparison",
        ylabel="Value",
        output_path=output_path,
    )



def _save_grouped_bar_chart(
    results_df: pd.DataFrame,
    metric_columns: list[str],
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Save a grouped bar chart for the specified result columns."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    settings = results_df["setting"].tolist()
    x_positions = list(range(len(settings)))
    total_metrics = len(metric_columns)
    width = 0.8 / total_metrics

    plt.figure(figsize=(8, 5))
    for index, column in enumerate(metric_columns):
        offsets = [x + (index - (total_metrics - 1) / 2) * width for x in x_positions]
        plt.bar(offsets, results_df[column].tolist(), width=width, label=column)

    plt.xticks(x_positions, settings)
    plt.title(title)
    plt.xlabel("Setting")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()



def _save_prediction_visualizations(
    unpruned_model: DecisionTreeClassifierCustom,
    pruned_model: DecisionTreeClassifierCustom,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Save confusion matrices, classification reports, and tree-level summaries."""

    labels = sorted(y_test.astype(str).unique().tolist())
    y_true = y_test.astype(str).tolist()

    unpruned_predictions = unpruned_model.predict(X_test)
    pruned_predictions = pruned_model.predict(X_test)

    save_confusion_matrix_plot(
        y_true,
        unpruned_predictions,
        labels,
        UNPRUNED_CONFUSION_MATRIX_PATH,
        "Confusion Matrix: unpruned",
    )
    save_confusion_matrix_plot(
        y_true,
        pruned_predictions,
        labels,
        PRUNED_CONFUSION_MATRIX_PATH,
        "Confusion Matrix: accuracy_strict",
    )

    save_classification_report_csv(
        y_true,
        unpruned_predictions,
        labels,
        UNPRUNED_CLASSIFICATION_REPORT_PATH,
    )
    save_classification_report_csv(
        y_true,
        pruned_predictions,
        labels,
        PRUNED_CLASSIFICATION_REPORT_PATH,
    )

    unpruned_level_summary = summarize_tree_by_level(unpruned_model)
    pruned_level_summary = summarize_tree_by_level(pruned_model)
    save_tree_level_summary_csv(unpruned_level_summary, UNPRUNED_TREE_LEVEL_PATH)
    save_tree_level_summary_csv(pruned_level_summary, PRUNED_TREE_LEVEL_PATH)
    save_tree_level_comparison_plot(
        unpruned_level_summary,
        pruned_level_summary,
        TREE_LEVEL_COMPARISON_PATH,
    )



def _export_tree_summary(model: DecisionTreeClassifierCustom, output_path: Path) -> None:
    """Export a simple text summary of the fitted tree structure."""

    if model.root is None:
        raise ValueError("The tree has not been fitted yet.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    _append_node_summary(model.root, lines, indent=0, branch_label=None)
    output_path.write_text("\n".join(lines), encoding="utf-8")



def _append_node_summary(
    node: TreeNode,
    lines: list[str],
    indent: int,
    branch_label: str | None,
) -> None:
    """Recursively append a readable tree summary."""

    prefix = "  " * indent
    if branch_label is not None:
        lines.append(f"{prefix}[branch={branch_label}]")
        prefix = "  " * (indent + 1)

    if node.is_leaf or not node.children:
        lines.append(
            f"{prefix}Leaf(prediction={node.prediction}, depth={node.depth}, n_samples={node.n_samples})"
        )
        return

    child_keys = sorted(node.children.keys())
    lines.append(
        f"{prefix}Node(split_feature={node.split_feature}, prediction={node.prediction}, "
        f"depth={node.depth}, n_samples={node.n_samples}, children={child_keys})"
    )
    for child_key in child_keys:
        _append_node_summary(node.children[child_key], lines, indent + 1, child_key)


if __name__ == "__main__":
    main()
