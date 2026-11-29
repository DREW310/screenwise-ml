from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screenwise_ml.evaluation import (
    classification_metrics,
    select_at_capacity,
    subgroup_metrics,
)
from screenwise_ml.monitor import build_score_reference, score_psi


def test_select_at_capacity_returns_exact_top_share() -> None:
    scores = np.array([0.1, 0.8, 0.5, 0.9, 0.2])

    selected = select_at_capacity(scores, capacity=0.4)

    assert selected.tolist() == [False, True, False, True, False]


def test_capacity_metrics_match_known_example() -> None:
    y_true = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.1, 0.8, 0.5, 0.9, 0.2])

    metrics = classification_metrics(y_true, scores, capacity=0.4)

    assert metrics["recall_at_capacity"] == 2 / 3
    assert metrics["precision_at_capacity"] == 1.0
    assert metrics["selection_rate"] == 0.4


def test_group_report_uses_one_overall_decision(sample_frame: pd.DataFrame) -> None:
    scores = np.linspace(0, 1, len(sample_frame))

    report = subgroup_metrics(
        sample_frame,
        sample_frame["Diabetes_binary"],
        scores,
        capacity=0.2,
    )

    assert set(report["attribute"]) == {"Sex", "Education", "Income", "AgeBand"}
    sex_rows = report.loc[report["attribute"] == "Sex", "rows"].sum()
    assert sex_rows == len(sample_frame)


def test_score_psi_detects_distribution_shift() -> None:
    reference_scores = np.linspace(0.01, 0.99, 100)
    reference = build_score_reference(reference_scores)

    assert score_psi(reference_scores, reference) == pytest.approx(0.0)
    assert score_psi(np.linspace(0.51, 0.99, 100), reference) > 0.0
