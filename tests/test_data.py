from __future__ import annotations

import pandas as pd
import pytest

from screenwise_ml.constants import TARGET_COLUMN
from screenwise_ml.data import split_dataset, validate_dataset


def test_validate_dataset_accepts_valid_frame(sample_frame: pd.DataFrame) -> None:
    validate_dataset(sample_frame, expected_rows=len(sample_frame))


def test_validate_dataset_rejects_out_of_range_code(sample_frame: pd.DataFrame) -> None:
    sample_frame.loc[0, "GenHlth"] = 6

    with pytest.raises(ValueError, match="GenHlth must be between 1 and 5"):
        validate_dataset(sample_frame)


def test_split_dataset_is_disjoint_and_stratified(sample_frame: pd.DataFrame) -> None:
    sample_frame = sample_frame.copy()
    sample_frame["row_id"] = range(len(sample_frame))
    # row_id makes it easy to check that no row appears in two splits.
    splits = split_dataset(
        sample_frame,
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        random_seed=42,
    )

    assert {name: len(frame) for name, frame in splits.items()} == {
        "train": 48,
        "validation": 16,
        "test": 16,
    }
    row_sets = {name: set(frame["row_id"]) for name, frame in splits.items()}
    assert row_sets["train"].isdisjoint(row_sets["validation"])
    assert row_sets["train"].isdisjoint(row_sets["test"])
    assert row_sets["validation"].isdisjoint(row_sets["test"])

    overall_rate = sample_frame[TARGET_COLUMN].mean()
    for split in splits.values():
        assert abs(split[TARGET_COLUMN].mean() - overall_rate) < 0.08
