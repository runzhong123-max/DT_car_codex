"""Data loading, summarization, and stratified splitting for Phase 1."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from .config import (
        COLUMN_NAMES,
        DATA_FILE,
        FEATURE_COLUMNS,
        RANDOM_SEED,
        SUMMARY_FILE,
        TARGET_COLUMN,
        TEST_RATIO,
        TRAIN_RATIO,
        VAL_RATIO,
    )
except ImportError:  # pragma: no cover - compatibility for `python src/run_phase1.py`
    from config import (  # type: ignore
        COLUMN_NAMES,
        DATA_FILE,
        FEATURE_COLUMNS,
        RANDOM_SEED,
        SUMMARY_FILE,
        TARGET_COLUMN,
        TEST_RATIO,
        TRAIN_RATIO,
        VAL_RATIO,
    )


def load_data() -> pd.DataFrame:
    """Load the Car Evaluation dataset from disk."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATA_FILE}. "
            "Please place the Car Evaluation dataset at data/car.data."
        )

    df = pd.read_csv(
        DATA_FILE,
        header=None,
        names=COLUMN_NAMES,
        dtype=str,
    )

    object_columns = df.select_dtypes(include="object").columns
    if len(object_columns) > 0:
        df[object_columns] = df[object_columns].apply(lambda column: column.str.strip())

    return df


def summarize_data(df: pd.DataFrame) -> dict:
    """Build a summary of dataset quality and categorical distributions."""

    summary: dict[str, object] = {
        "n_samples": int(len(df)),
        "n_features": int(len(FEATURE_COLUMNS)),
        "missing_values_per_column": {
            column: int(count) for column, count in df.isna().sum().to_dict().items()
        },
        "duplicated_rows": int(df.duplicated().sum()),
        "class_distribution": _series_distribution(df[TARGET_COLUMN]),
        "unique_values_per_column": {},
    }

    unique_values_per_column: dict[str, dict[str, object]] = {}
    for column in df.columns:
        unique_values = sorted(df[column].dropna().unique().tolist())
        unique_values_per_column[column] = {
            "count": int(len(unique_values)),
            "values": unique_values,
        }

    summary["unique_values_per_column"] = unique_values_per_column
    return summary


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split the dataset into stratified train, validation, and test partitions."""

    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    val_ratio_within_train_val = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=val_ratio_within_train_val,
        random_state=RANDOM_SEED,
        stratify=y_train_val,
    )

    return (
        x_train.reset_index(drop=True),
        x_val.reset_index(drop=True),
        x_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_split_summary(y_train: pd.Series, y_val: pd.Series, y_test: pd.Series) -> dict:
    """Summarize split sizes and class distributions for each partition."""

    return {
        "split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "split_class_distribution": {
            "train": _series_distribution(y_train),
            "val": _series_distribution(y_val),
            "test": _series_distribution(y_test),
        },
    }


def save_summary(summary: dict, output_path: Path = SUMMARY_FILE) -> None:
    """Persist the dataset summary as UTF-8 JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)


def _series_distribution(series: pd.Series) -> dict[str, int]:
    """Convert value counts to a JSON-friendly dictionary."""

    value_counts = series.value_counts(dropna=False).sort_index()
    return {str(label): int(count) for label, count in value_counts.to_dict().items()}
