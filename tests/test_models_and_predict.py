from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from screenwise_ml.config import load_config
from screenwise_ml.constants import MODEL_FEATURES, SENSITIVE_FEATURES, TARGET_COLUMN
from screenwise_ml.models import build_candidates
from screenwise_ml.predict import predict_batch, validate_prediction_input


def test_sensitive_features_are_not_model_inputs() -> None:
    assert set(SENSITIVE_FEATURES).isdisjoint(MODEL_FEATURES)


def test_candidate_set_has_expected_models() -> None:
    candidates = build_candidates(load_config(), positive_class_weight=6.0)

    assert set(candidates) == {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting_balanced",
        "hist_gradient_boosting_unweighted",
        "xgboost_balanced",
        "xgboost_unweighted",
        "lightgbm_balanced",
        "lightgbm_unweighted",
    }


def test_prediction_contract_rejects_missing_model_values(sample_frame: pd.DataFrame) -> None:
    input_frame = sample_frame.drop(columns=TARGET_COLUMN).iloc[:2].copy()
    input_frame.loc[0, "BMI"] = None

    with pytest.raises(ValueError, match="missing values"):
        validate_prediction_input(input_frame)


def test_predict_batch_creates_capacity_limited_queue(
    sample_frame: pd.DataFrame,
    tmp_path: Path,
) -> None:
    config = load_config()
    model = build_candidates(config, positive_class_weight=6.0)["logistic_regression"]
    model.fit(sample_frame[MODEL_FEATURES], sample_frame[TARGET_COLUMN])
    bundle = {
        "model": model,
        "model_name": "logistic_regression",
        "model_version": "test",
        "feature_columns": MODEL_FEATURES,
        "default_capacity": 0.2,
    }
    model_path = tmp_path / "model.joblib"
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"
    joblib.dump(bundle, model_path)
    sample_frame.drop(columns=TARGET_COLUMN).iloc[:10].to_csv(input_path, index=False)

    output = predict_batch(input_path, output_path, model_path=model_path)

    assert output_path.exists()
    assert output["prioritize_for_screening"].sum() == 2
    assert output["priority_rank"].nunique() == 10
    assert output["priority_score"].between(0, 1).all()
