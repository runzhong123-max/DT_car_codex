"""Project-wide configuration for Phase 1."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
DATA_FILE: Path = DATA_DIR / "car.data"
SUMMARY_FILE: Path = RESULTS_DIR / "data_summary.json"

COLUMN_NAMES: list[str] = [
    "buying",
    "maint",
    "doors",
    "persons",
    "lug_boot",
    "safety",
    "class",
]
TARGET_COLUMN: str = "class"
FEATURE_COLUMNS: list[str] = [column for column in COLUMN_NAMES if column != TARGET_COLUMN]

RANDOM_SEED: int = 42
TRAIN_RATIO: float = 0.6
VAL_RATIO: float = 0.2
TEST_RATIO: float = 0.2

_ratio_sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
if abs(_ratio_sum - 1.0) > 1e-9:
    raise ValueError(
        "TRAIN_RATIO, VAL_RATIO, and TEST_RATIO must sum to 1.0, "
        f"but got {_ratio_sum:.12f}."
    )
