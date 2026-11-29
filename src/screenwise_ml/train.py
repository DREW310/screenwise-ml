"""Train candidate models, choose one, and write the model and results."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.model_selection import StratifiedKFold, cross_validate

from screenwise_ml import __version__
from screenwise_ml.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from screenwise_ml.constants import MODEL_FEATURES, SENSITIVE_FEATURES, TARGET_COLUMN
from screenwise_ml.data import load_splits
from screenwise_ml.evaluation import (
    bootstrap_confidence_intervals,
    capacity_curve,
    classification_metrics,
    subgroup_metrics,
)
from screenwise_ml.models import build_candidates
from screenwise_ml.monitor import build_score_reference

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
MODEL_PATH = ARTIFACTS_DIR / "screenwise_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"


def _primitive_params(model: BaseEstimator) -> dict[str, str | int | float | bool]:
    """Keep MLflow parameters readable instead of logging full estimator objects."""
    primitive_types = (str, int, float, bool, type(None))
    return {
        key: value
        for key, value in model.get_params(deep=True).items()
        if isinstance(value, primitive_types) and "__" in key
    }


def _fit_candidate(
    name: str,
    model: BaseEstimator,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    capacity: float,
    cv_folds: int,
    random_seed: int,
) -> tuple[BaseEstimator, dict[str, float], dict[str, float]]:
    """Cross-validate one model, fit it, and score the validation set."""
    x_train = train[MODEL_FEATURES]
    y_train = train[TARGET_COLUMN]
    x_validation = validation[MODEL_FEATURES]
    y_validation = validation[TARGET_COLUMN]
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)

    with mlflow.start_run(run_name=name):
        start = time.perf_counter()
        cv_output = cross_validate(
            model,
            x_train,
            y_train,
            cv=cv,
            scoring={"average_precision": "average_precision", "roc_auc": "roc_auc"},
            n_jobs=1,
            return_train_score=False,
        )
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - start

        validation_scores = model.predict_proba(x_validation)[:, 1]
        validation_metrics = classification_metrics(
            y_validation,
            validation_scores,
            capacity=capacity,
        )
        cv_metrics = {
            "cv_average_precision_mean": float(cv_output["test_average_precision"].mean()),
            "cv_average_precision_std": float(cv_output["test_average_precision"].std()),
            "cv_roc_auc_mean": float(cv_output["test_roc_auc"].mean()),
            "cv_roc_auc_std": float(cv_output["test_roc_auc"].std()),
            "training_seconds": float(training_seconds),
        }

        mlflow.log_params({"candidate": name, "capacity": capacity, **_primitive_params(model)})
        prefixed_validation = {
            f"validation_{key}": value for key, value in validation_metrics.items()
        }
        mlflow.log_metrics({**cv_metrics, **prefixed_validation})
    return model, cv_metrics, validation_metrics


def _comparison_plot(comparison: pd.DataFrame) -> None:
    """Plot the two validation metrics used to compare models."""
    comparison = comparison.copy()
    comparison["model"] = comparison["model"].str.replace("_", " ").str.title()
    plot_frame = comparison.melt(
        id_vars="model",
        value_vars=["validation_recall_at_capacity", "validation_average_precision"],
        var_name="metric",
        value_name="score",
    )
    plot_frame["metric"] = plot_frame["metric"].map(
        {
            "validation_recall_at_capacity": "Recall at capacity",
            "validation_average_precision": "Average precision",
        }
    )
    plt.figure(figsize=(12, 6))
    axis = sns.barplot(data=plot_frame, x="model", y="score", hue="metric")
    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
    plt.ylim(0, 1)
    plt.xlabel("")
    plt.ylabel("Validation score")
    plt.xticks(rotation=15, ha="right")
    plt.title("Model comparison on validation data")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=180)
    plt.close()


def _test_plots(
    y_test: pd.Series,
    test_scores: np.ndarray,
    curve: pd.DataFrame,
    subgroups: pd.DataFrame,
    feature_importance: pd.DataFrame,
) -> None:
    """Write the final performance, capacity, subgroup, and feature plots."""
    _, axis = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(y_test, test_scores, ax=axis, name="Selected model")
    axis.axhline(y_test.mean(), color="grey", linestyle="--", label="Prevalence")
    axis.set_title("Test-set precision-recall curve")
    axis.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "test_precision_recall_curve.png", dpi=180)
    plt.close()

    _, axis = plt.subplots(figsize=(8, 5))
    axis.plot(curve["capacity"], curve["recall"], marker="o", label="Recall")
    axis.plot(curve["capacity"], curve["precision"], marker="o", label="Precision")
    axis.set(xlabel="Screening capacity", ylabel="Score", ylim=(0, 1))
    axis.set_title("Test-set trade-off by screening capacity")
    axis.grid(alpha=0.2)
    axis.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "capacity_tradeoff.png", dpi=180)
    plt.close()

    subgroup_plot = subgroups.copy()
    subgroup_plot["label"] = subgroup_plot["attribute"] + ": " + subgroup_plot["group"]
    subgroup_plot.loc[subgroup_plot["small_group_warning"], "label"] += " *"
    subgroup_plot = subgroup_plot.sort_values(["attribute", "recall"])
    _, axis = plt.subplots(figsize=(10, 10))
    axis.scatter(subgroup_plot["recall"], subgroup_plot["label"], label="Recall", s=35)
    axis.scatter(
        subgroup_plot["selection_rate"],
        subgroup_plot["label"],
        label="Selection rate",
        s=35,
    )
    axis.set(xlabel="Rate", xlim=(0, 1))
    axis.set_title("Test-set group results at the overall capacity rule\n* small sample")
    axis.grid(axis="x", alpha=0.2)
    axis.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "subgroup_results.png", dpi=180)
    plt.close()

    top = feature_importance.head(12).sort_values("importance_mean")
    _, axis = plt.subplots(figsize=(8, 6))
    axis.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], alpha=0.85)
    axis.set_xlabel("Decrease in average precision after permutation")
    axis.set_title("Test-set permutation importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "permutation_importance.png", dpi=180)
    plt.close()


def _permutation_importance_table(
    model: BaseEstimator,
    test: pd.DataFrame,
    *,
    random_seed: int,
) -> pd.DataFrame:
    """Measure feature importance on at most 20,000 test rows."""
    sample_size = min(20_000, len(test))
    sample = test.sample(n=sample_size, random_state=random_seed)
    result = permutation_importance(
        model,
        sample[MODEL_FEATURES],
        sample[TARGET_COLUMN],
        scoring="average_precision",
        n_repeats=5,
        n_jobs=1,
        random_state=random_seed,
    )
    return pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)


def train(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Run the complete experiment and return the serializable result summary."""
    config = load_config(config_path)
    splits = load_splits()
    train_frame = splits["train"]
    validation_frame = splits["validation"]
    test_frame = splits["test"]

    capacity = float(config["decision"]["screening_capacity"])
    selection_metric = str(config["decision"]["selection_metric"])
    random_seed = int(config["project"]["random_seed"])
    cv_folds = int(config["evaluation"]["cv_folds"])

    for directory in [ARTIFACTS_DIR, FIGURES_DIR, TABLES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("screenwise-ml")

    fitted_models: dict[str, BaseEstimator] = {}
    validation_results: dict[str, dict[str, float]] = {}
    cv_results: dict[str, dict[str, float]] = {}
    comparison_rows = []
    positive_rows = int(train_frame[TARGET_COLUMN].sum())
    # XGBoost and LightGBM use the negative-to-positive ratio for balanced training.
    positive_class_weight = (len(train_frame) - positive_rows) / positive_rows

    for name, candidate in build_candidates(
        config,
        positive_class_weight=positive_class_weight,
    ).items():
        print(f"Training {name}...")
        fitted, cv_metrics, validation_metrics = _fit_candidate(
            name,
            candidate,
            train_frame,
            validation_frame,
            capacity=capacity,
            cv_folds=cv_folds,
            random_seed=random_seed,
        )
        fitted_models[name] = fitted
        cv_results[name] = cv_metrics
        validation_results[name] = validation_metrics
        comparison_rows.append(
            {
                "model": name,
                **cv_metrics,
                "validation_recall_at_capacity": validation_metrics["recall_at_capacity"],
                "validation_precision_at_capacity": validation_metrics["precision_at_capacity"],
                "validation_lift_at_capacity": validation_metrics["lift_at_capacity"],
                "validation_average_precision": validation_metrics["average_precision"],
                "validation_roc_auc": validation_metrics["roc_auc"],
            }
        )

    # Choose by the configured validation metric. Average precision breaks a tie.
    selected_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name][selection_metric],
            validation_results[name]["average_precision"],
        ),
    )
    selection_model = fitted_models[selected_name]
    selected_validation_scores = selection_model.predict_proba(validation_frame[MODEL_FEATURES])[
        :, 1
    ]

    comparison = pd.DataFrame(comparison_rows).sort_values(
        [f"validation_{selection_metric}", "validation_average_precision"],
        ascending=False,
    )
    comparison.to_csv(TABLES_DIR / "model_comparison.csv", index=False)
    _comparison_plot(comparison)

    # Refit the chosen model on every row available before the test set.
    final_training_frame = pd.concat([train_frame, validation_frame], ignore_index=True)
    final_model = clone(selection_model)
    final_model.fit(
        final_training_frame[MODEL_FEATURES],
        final_training_frame[TARGET_COLUMN],
    )

    # Calculate test metrics after the final model has been fitted.
    test_scores = final_model.predict_proba(test_frame[MODEL_FEATURES])[:, 1]
    test_metrics = classification_metrics(
        test_frame[TARGET_COLUMN],
        test_scores,
        capacity=capacity,
    )
    intervals = bootstrap_confidence_intervals(
        test_frame[TARGET_COLUMN],
        test_scores,
        capacity=capacity,
        samples=int(config["evaluation"]["bootstrap_samples"]),
        confidence_level=float(config["evaluation"]["confidence_level"]),
        random_seed=random_seed,
    )
    curve = capacity_curve(test_frame[TARGET_COLUMN], test_scores)
    subgroups = subgroup_metrics(
        test_frame,
        test_frame[TARGET_COLUMN],
        test_scores,
        capacity=capacity,
    )
    feature_importance = _permutation_importance_table(
        final_model,
        test_frame,
        random_seed=random_seed,
    )

    curve.to_csv(TABLES_DIR / "capacity_curve.csv", index=False)
    subgroups.to_csv(TABLES_DIR / "subgroup_metrics.csv", index=False)
    feature_importance.to_csv(TABLES_DIR / "permutation_importance.csv", index=False)
    _test_plots(test_frame[TARGET_COLUMN], test_scores, curve, subgroups, feature_importance)

    model_bundle = {
        "model": final_model,
        "model_name": selected_name,
        "model_version": __version__,
        "feature_columns": MODEL_FEATURES,
        "default_capacity": capacity,
        "score_reference": build_score_reference(selected_validation_scores),
    }
    joblib.dump(model_bundle, MODEL_PATH)

    summary: dict[str, Any] = {
        "selected_model": selected_name,
        "selection_metric": selection_metric,
        "screening_capacity": capacity,
        "model_features": MODEL_FEATURES,
        "excluded_sensitive_features": SENSITIVE_FEATURES,
        "training_positive_class_weight": positive_class_weight,
        "final_training_rows": len(final_training_frame),
        "cross_validation": cv_results,
        "validation": validation_results,
        "test": test_metrics,
        "test_confidence_intervals": intervals,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with mlflow.start_run(run_name=f"final_{selected_name}"):
        mlflow.log_params(
            {
                "selected_model": selected_name,
                "selection_metric": selection_metric,
                "capacity": capacity,
                "feature_count": len(MODEL_FEATURES),
                "final_training_rows": len(final_training_frame),
                "sensitive_features_excluded": ",".join(SENSITIVE_FEATURES),
            }
        )
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifacts(str(REPORTS_DIR), artifact_path="reports")

    print(f"Selected model: {selected_name}")
    print(f"Test recall at {capacity:.0%} capacity: {test_metrics['recall_at_capacity']:.3f}")
    print(f"Test precision at {capacity:.0%} capacity: {test_metrics['precision_at_capacity']:.3f}")
    print(f"Test lift: {test_metrics['lift_at_capacity']:.2f}x")
    print(f"Model artifact: {MODEL_PATH}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
