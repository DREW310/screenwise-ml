"""Score a CSV and produce a capacity-limited screening priority queue."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from screenwise_ml.config import PROJECT_ROOT
from screenwise_ml.constants import BINARY_FEATURES, BOUNDED_FEATURES, MODEL_FEATURES
from screenwise_ml.evaluation import select_at_capacity

DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "screenwise_model.joblib"


def validate_prediction_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert model columns to numbers and check the survey codes."""
    missing_columns = sorted(set(MODEL_FEATURES) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Prediction input is missing model features: {missing_columns}.")
    if frame.empty:
        raise ValueError("Prediction input must contain at least one row.")

    clean = frame.copy()
    clean[MODEL_FEATURES] = clean[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
    if np.isinf(clean[MODEL_FEATURES].to_numpy(dtype=float)).any():
        raise ValueError("Prediction input contains infinite values.")
    missing = clean[MODEL_FEATURES].isna().sum()
    if missing.any():
        missing_by_column = missing[missing > 0].to_dict()
        raise ValueError(f"Prediction input contains missing values: {missing_by_column}.")

    for column in set(BINARY_FEATURES) & set(MODEL_FEATURES):
        observed = set(clean[column].dropna().unique())
        if not observed <= {0, 1}:
            raise ValueError(f"{column} must contain only 0 or 1.")
    for column, (lower, upper) in BOUNDED_FEATURES.items():
        if column not in MODEL_FEATURES:
            continue
        observed = clean[column].dropna()
        if not observed.between(lower, upper).all():
            raise ValueError(f"{column} must be between {lower} and {upper}.")
    return clean


def predict_batch(
    input_path: Path | str,
    output_path: Path | str,
    *,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    capacity: float | None = None,
) -> pd.DataFrame:
    """Rank one batch and mark exactly the number of records capacity allows."""
    bundle = joblib.load(model_path)
    input_frame = pd.read_csv(input_path)
    clean = validate_prediction_input(input_frame)

    chosen_capacity = float(bundle["default_capacity"] if capacity is None else capacity)
    scores = bundle["model"].predict_proba(clean[bundle["feature_columns"]])[:, 1]
    selected = select_at_capacity(scores, chosen_capacity)

    # Keep the original columns so the result can be joined back to the source system.
    output = input_frame.copy()
    output["priority_score"] = scores
    output["priority_rank"] = pd.Series(scores).rank(method="first", ascending=False).astype(int)
    output["prioritize_for_screening"] = selected.astype(int)
    output["model_version"] = bundle["model_version"]

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    print(f"Scored rows: {len(output):,}")
    print(f"Prioritized rows: {int(selected.sum()):,} ({selected.mean():.2%})")
    print(f"Output: {destination}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--capacity", type=float, default=None)
    args = parser.parse_args()
    predict_batch(
        args.input_csv,
        args.output_csv,
        model_path=args.model,
        capacity=args.capacity,
    )


if __name__ == "__main__":
    main()
