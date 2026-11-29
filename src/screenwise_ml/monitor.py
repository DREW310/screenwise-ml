"""Monitor priority-score drift and observed batch performance."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from screenwise_ml.constants import TARGET_COLUMN
from screenwise_ml.evaluation import classification_metrics
from screenwise_ml.predict import DEFAULT_MODEL_PATH, validate_prediction_input


def build_score_reference(scores: np.ndarray, *, bins: int = 10) -> dict[str, list[float]]:
    """Store the validation score distribution in fixed probability bins."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    counts, _ = np.histogram(scores, bins=edges)
    proportions = counts / counts.sum()
    return {
        "bin_edges": edges.tolist(),
        "proportions": proportions.tolist(),
    }


def score_psi(scores: np.ndarray, reference: dict[str, list[float]]) -> float:
    """Calculate population stability index against the validation reference."""
    edges = np.asarray(reference["bin_edges"], dtype=float)
    expected = np.asarray(reference["proportions"], dtype=float)
    observed_counts, _ = np.histogram(scores, bins=edges)
    observed = observed_counts / observed_counts.sum()

    # Empty score bins are replaced by a very small value before taking the log.
    epsilon = 1e-6
    expected = np.clip(expected, epsilon, None)
    observed = np.clip(observed, epsilon, None)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def monitor_batch(
    input_path: Path | str,
    output_path: Path | str,
    *,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Write score drift and optional labelled metrics for one incoming batch."""
    bundle = joblib.load(model_path)
    frame = pd.read_csv(input_path)
    clean = validate_prediction_input(frame)
    scores = bundle["model"].predict_proba(clean[bundle["feature_columns"]])[:, 1]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
        "rows": len(frame),
        "priority_score_mean": float(scores.mean()),
        "priority_score_std": float(scores.std()),
        "priority_score_psi": score_psi(scores, bundle["score_reference"]),
        "score_reference_split": "validation",
    }

    if TARGET_COLUMN in frame.columns:
        labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
        if not set(labels.unique()) <= {0, 1}:
            raise ValueError(f"{TARGET_COLUMN} must contain only 0 or 1.")
        report["observed_performance"] = classification_metrics(
            labels,
            scores,
            capacity=float(bundle["default_capacity"]),
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Monitored rows: {len(frame):,}")
    print(f"Priority-score PSI: {report['priority_score_psi']:.4f}")
    print(f"Output: {destination}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    monitor_batch(args.input_csv, args.output_json, model_path=args.model)


if __name__ == "__main__":
    main()
