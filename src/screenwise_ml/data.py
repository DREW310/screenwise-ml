"""Download, check, and split the UCI diabetes indicators dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

from screenwise_ml.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from screenwise_ml.constants import (
    ALL_FEATURES,
    BINARY_FEATURES,
    BOUNDED_FEATURES,
    TARGET_COLUMN,
)

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "cdc_diabetes_health_indicators.csv"
SPLIT_PATHS = {
    "train": PROCESSED_DATA_DIR / "train.csv.gz",
    "validation": PROCESSED_DATA_DIR / "validation.csv.gz",
    "test": PROCESSED_DATA_DIR / "test.csv.gz",
}


def _assert_integer_like(series: pd.Series, column: str) -> None:
    values = series.dropna().to_numpy(dtype=float)
    if not np.all(np.equal(values, np.floor(values))):
        raise ValueError(f"{column} must contain integer-coded values.")


def validate_dataset(
    frame: pd.DataFrame,
    *,
    expected_rows: int | None = None,
    require_target: bool = True,
) -> None:
    """Validate column names, numeric ranges, missing values, and target labels."""
    expected_columns = ALL_FEATURES + ([TARGET_COLUMN] if require_target else [])
    missing_columns = sorted(set(expected_columns) - set(frame.columns))
    unexpected_columns = sorted(set(frame.columns) - set(expected_columns))
    if missing_columns or unexpected_columns:
        raise ValueError(
            f"Schema mismatch. Missing columns: {missing_columns}; "
            f"unexpected columns: {unexpected_columns}."
        )

    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} rows, found {len(frame):,}.")
    if frame.empty:
        raise ValueError("Dataset must contain at least one row.")

    numeric = frame[expected_columns].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Dataset contains infinite values.")

    feature_columns = ALL_FEATURES
    if numeric[feature_columns].isna().any().any():
        missing = numeric[feature_columns].isna().sum()
        raise ValueError(
            f"Feature columns contain missing values: {missing[missing > 0].to_dict()}."
        )

    for column in BINARY_FEATURES:
        observed = set(numeric[column].dropna().unique())
        if not observed <= {0, 1}:
            raise ValueError(f"{column} must contain only 0 and 1; found {sorted(observed)}.")
        _assert_integer_like(numeric[column], column)

    for column, (lower, upper) in BOUNDED_FEATURES.items():
        observed = numeric[column].dropna()
        if not observed.between(lower, upper).all():
            raise ValueError(f"{column} must be between {lower} and {upper}.")
        _assert_integer_like(observed, column)

    if require_target:
        if numeric[TARGET_COLUMN].isna().any():
            raise ValueError("Target column contains missing values.")
        labels = set(numeric[TARGET_COLUMN].unique())
        if labels != {0, 1}:
            raise ValueError(f"Target must contain both 0 and 1; found {sorted(labels)}.")


def download_dataset(config_path: Path | str = DEFAULT_CONFIG_PATH) -> pd.DataFrame:
    """Download UCI dataset 891 and save it as a local CSV."""
    config = load_config(config_path)
    dataset_id = int(config["data"]["dataset_id"])
    expected_rows = int(config["data"]["expected_rows"])

    dataset = fetch_ucirepo(id=dataset_id)
    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()
    frame = pd.concat([features, target], axis=1)
    frame = frame[ALL_FEATURES + [TARGET_COLUMN]].astype(int)
    validate_dataset(frame, expected_rows=expected_rows)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RAW_DATA_PATH, index=False)
    return frame


def load_raw_data(config_path: Path | str = DEFAULT_CONFIG_PATH) -> pd.DataFrame:
    """Load and check the downloaded CSV."""
    config = load_config(config_path)
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw data not found at {RAW_DATA_PATH}. Run `screenwise-data download` first."
        )

    frame = pd.read_csv(RAW_DATA_PATH)
    validate_dataset(frame, expected_rows=int(config["data"]["expected_rows"]))
    return frame


def split_dataset(
    frame: pd.DataFrame,
    *,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    random_seed: int,
) -> dict[str, pd.DataFrame]:
    """Split the rows into train, validation, and test sets."""
    if abs(train_fraction + validation_fraction + test_fraction - 1.0) > 1e-9:
        raise ValueError("Split fractions must sum to 1.0.")

    train, remainder = train_test_split(
        frame,
        train_size=train_fraction,
        stratify=frame[TARGET_COLUMN],
        random_state=random_seed,
    )
    # Split the remaining rows in the requested validation/test ratio.
    validation_share_of_remainder = validation_fraction / (validation_fraction + test_fraction)
    validation, test = train_test_split(
        remainder,
        train_size=validation_share_of_remainder,
        stratify=remainder[TARGET_COLUMN],
        random_state=random_seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def prepare_splits(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, pd.DataFrame]:
    """Validate raw data, create splits, and write compressed local CSV files."""
    config = load_config(config_path)
    frame = load_raw_data(config_path)
    splits = split_dataset(
        frame,
        train_fraction=float(config["data"]["train_fraction"]),
        validation_fraction=float(config["data"]["validation_fraction"]),
        test_fraction=float(config["data"]["test_fraction"]),
        random_seed=int(config["project"]["random_seed"]),
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        validate_dataset(split)
        split.to_csv(SPLIT_PATHS[name], index=False, compression="gzip")
    return splits


def load_splits() -> dict[str, pd.DataFrame]:
    """Load and validate prepared splits."""
    missing = [str(path) for path in SPLIT_PATHS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Prepared splits are missing: {missing}. Run `screenwise-data prepare` first."
        )
    splits = {name: pd.read_csv(path) for name, path in SPLIT_PATHS.items()}
    for split in splits.values():
        validate_dataset(split)
    return splits


def _print_summary(frame: pd.DataFrame) -> None:
    """Print the fields most useful after a download."""
    print(f"Rows: {len(frame):,}")
    print(f"Features: {len(ALL_FEATURES)}")
    print(f"Positive rows: {int(frame[TARGET_COLUMN].sum()):,}")
    print(f"Positive rate: {frame[TARGET_COLUMN].mean():.2%}")
    print(f"Raw CSV: {RAW_DATA_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "prepare", "all"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    if args.command in {"download", "all"}:
        _print_summary(download_dataset(args.config))
    if args.command in {"prepare", "all"}:
        splits = prepare_splits(args.config)
        for name, split in splits.items():
            positive_rate = split[TARGET_COLUMN].mean()
            print(f"{name.title()}: {len(split):,} rows ({positive_rate:.2%} positive)")


if __name__ == "__main__":
    main()
