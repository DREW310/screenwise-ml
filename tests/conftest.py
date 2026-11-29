from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screenwise_ml.constants import ALL_FEATURES, TARGET_COLUMN


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Return a small valid frame with enough variation for model tests."""
    rng = np.random.default_rng(7)
    rows = 80
    frame = pd.DataFrame(
        {
            "HighBP": rng.integers(0, 2, rows),
            "HighChol": rng.integers(0, 2, rows),
            "CholCheck": rng.integers(0, 2, rows),
            "BMI": rng.integers(18, 48, rows),
            "Smoker": rng.integers(0, 2, rows),
            "Stroke": rng.integers(0, 2, rows),
            "HeartDiseaseorAttack": rng.integers(0, 2, rows),
            "PhysActivity": rng.integers(0, 2, rows),
            "Fruits": rng.integers(0, 2, rows),
            "Veggies": rng.integers(0, 2, rows),
            "HvyAlcoholConsump": rng.integers(0, 2, rows),
            "AnyHealthcare": rng.integers(0, 2, rows),
            "NoDocbcCost": rng.integers(0, 2, rows),
            "GenHlth": rng.integers(1, 6, rows),
            "MentHlth": rng.integers(0, 31, rows),
            "PhysHlth": rng.integers(0, 31, rows),
            "DiffWalk": rng.integers(0, 2, rows),
            "Sex": rng.integers(0, 2, rows),
            "Age": rng.integers(1, 14, rows),
            "Education": rng.integers(1, 7, rows),
            "Income": rng.integers(1, 9, rows),
        }
    )
    # Add a clear pattern so the small model test has both target classes.
    frame[TARGET_COLUMN] = ((frame["HighBP"] + (frame["BMI"] >= 32)) >= 1).astype(int)
    return frame[ALL_FEATURES + [TARGET_COLUMN]]
