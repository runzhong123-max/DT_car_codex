"""Entry point for DT_car_codex Phase 1."""

from __future__ import annotations

from pathlib import Path

try:
    from .config import SUMMARY_FILE
    from .preprocess import (
        build_split_summary,
        load_data,
        save_summary,
        split_data,
        summarize_data,
    )
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase1.py`
    from config import SUMMARY_FILE  # type: ignore
    from preprocess import (  # type: ignore
        build_split_summary,
        load_data,
        save_summary,
        split_data,
        summarize_data,
    )


def main() -> None:
    """Run Phase 1: load data, summarize it, split it, and save the summary."""

    df = load_data()
    summary = summarize_data(df)

    _, _, _, y_train, y_val, y_test = split_data(df)
    split_summary = build_split_summary(y_train, y_val, y_test)
    summary.update(split_summary)

    save_summary(summary, output_path=SUMMARY_FILE)
    _print_summary(summary, SUMMARY_FILE)


def _print_summary(summary: dict, summary_path: Path) -> None:
    """Print the key Phase 1 statistics to the terminal."""

    print(f"Samples: {summary['n_samples']}")
    print(f"Features: {summary['n_features']}")
    print(f"Duplicated rows: {summary['duplicated_rows']}")

    print("Missing values per column:")
    for column, count in summary["missing_values_per_column"].items():
        print(f"  {column}: {count}")

    print("Class distribution:")
    for label, count in summary["class_distribution"].items():
        print(f"  {label}: {count}")

    print("Split sizes:")
    for split_name, split_size in summary["split_sizes"].items():
        print(f"  {split_name}: {split_size}")

    print("Split class distribution:")
    for split_name, distribution in summary["split_class_distribution"].items():
        print(f"  {split_name}:")
        for label, count in distribution.items():
            print(f"    {label}: {count}")

    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
