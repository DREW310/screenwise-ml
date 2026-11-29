"""Build the models compared during training."""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def build_candidates(
    config: dict[str, Any],
    *,
    positive_class_weight: float,
) -> dict[str, BaseEstimator]:
    """Return baseline, forest, and boosting models with fixed settings."""
    seed = int(config["project"]["random_seed"])
    model_config = config["models"]

    logistic = model_config["logistic_regression"]
    forest = model_config["random_forest"]
    boosting = model_config["hist_gradient_boosting"]
    xgboost = model_config["xgboost"]
    lightgbm = model_config["lightgbm"]

    histogram_boosting = Pipeline(
        steps=[
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=float(boosting["learning_rate"]),
                    max_iter=int(boosting["max_iter"]),
                    max_leaf_nodes=int(boosting["max_leaf_nodes"]),
                    l2_regularization=float(boosting["l2_regularization"]),
                    class_weight="balanced",
                    early_stopping=True,
                    random_state=seed,
                ),
            )
        ]
    )
    xgboost_model = Pipeline(
        steps=[
            (
                "classifier",
                XGBClassifier(
                    n_estimators=int(xgboost["n_estimators"]),
                    learning_rate=float(xgboost["learning_rate"]),
                    max_depth=int(xgboost["max_depth"]),
                    min_child_weight=float(xgboost["min_child_weight"]),
                    subsample=float(xgboost["subsample"]),
                    colsample_bytree=float(xgboost["colsample_bytree"]),
                    reg_alpha=float(xgboost["reg_alpha"]),
                    reg_lambda=float(xgboost["reg_lambda"]),
                    scale_pos_weight=positive_class_weight,
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=seed,
                ),
            )
        ]
    )
    lightgbm_model = Pipeline(
        steps=[
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=int(lightgbm["n_estimators"]),
                    learning_rate=float(lightgbm["learning_rate"]),
                    num_leaves=int(lightgbm["num_leaves"]),
                    min_child_samples=int(lightgbm["min_child_samples"]),
                    subsample=float(lightgbm["subsample"]),
                    subsample_freq=1,
                    colsample_bytree=float(lightgbm["colsample_bytree"]),
                    reg_alpha=float(lightgbm["reg_alpha"]),
                    reg_lambda=float(lightgbm["reg_lambda"]),
                    scale_pos_weight=positive_class_weight,
                    n_jobs=-1,
                    random_state=seed,
                    verbosity=-1,
                ),
            )
        ]
    )

    # Every model is saved as one Pipeline object. Only logistic regression needs scaling.
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=float(logistic["C"]),
                        class_weight="balanced",
                        max_iter=int(logistic["max_iter"]),
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=int(forest["n_estimators"]),
                        max_depth=int(forest["max_depth"]),
                        min_samples_leaf=int(forest["min_samples_leaf"]),
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting_balanced": histogram_boosting,
        "hist_gradient_boosting_unweighted": clone(histogram_boosting).set_params(
            classifier__class_weight=None
        ),
        "xgboost_balanced": xgboost_model,
        "xgboost_unweighted": clone(xgboost_model).set_params(classifier__scale_pos_weight=1.0),
        "lightgbm_balanced": lightgbm_model,
        "lightgbm_unweighted": clone(lightgbm_model).set_params(classifier__scale_pos_weight=1.0),
    }
