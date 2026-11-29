"""Create a data summary and a small set of training-data figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from screenwise_ml.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT
from screenwise_ml.constants import TARGET_COLUMN
from screenwise_ml.data import load_raw_data, load_splits

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def generate_eda(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, object]:
    """Summarize the raw data and plot the training split."""
    raw = load_raw_data(config_path)
    train = load_splits()["train"]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "rows": len(raw),
        "columns": len(raw.columns),
        "positive_rows": int(raw[TARGET_COLUMN].sum()),
        "positive_rate": float(raw[TARGET_COLUMN].mean()),
        "missing_values": int(raw.isna().sum().sum()),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "note_on_duplicates": (
            "Rows have no respondent ID. Identical survey profiles are reported, not removed, "
            "because they can represent different respondents."
        ),
        "feature_ranges": {
            column: {"min": float(raw[column].min()), "max": float(raw[column].max())}
            for column in raw.columns
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "data_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    counts = train[TARGET_COLUMN].value_counts().rename(index={0: "No", 1: "Yes"})
    _, axis = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, ax=axis, hue=counts.index, legend=False)
    axis.set(xlabel="Self-reported prediabetes or diabetes", ylabel="Training rows")
    axis.set_title("Training-set target distribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "target_distribution.png", dpi=180)
    plt.close()

    subgroup_frame = pd.concat(
        [
            train.groupby("Sex", observed=True)[TARGET_COLUMN]
            .agg(["mean", "size"])
            .reset_index()
            .assign(attribute="Sex", group=lambda data: data["Sex"].map({0: "Female", 1: "Male"})),
            train.groupby("Income", observed=True)[TARGET_COLUMN]
            .agg(["mean", "size"])
            .reset_index()
            .assign(attribute="Income", group=lambda data: data["Income"].astype(int).astype(str)),
            train.groupby("Education", observed=True)[TARGET_COLUMN]
            .agg(["mean", "size"])
            .reset_index()
            .assign(
                attribute="Education",
                group=lambda data: data["Education"].astype(int).astype(str),
            ),
        ],
        ignore_index=True,
    )
    subgroup_frame["label"] = subgroup_frame["attribute"] + ": " + subgroup_frame["group"]
    _, axis = plt.subplots(figsize=(9, 7))
    sns.barplot(data=subgroup_frame, y="label", x="mean", hue="attribute", ax=axis, dodge=False)
    axis.set(xlabel="Observed positive rate in training data", ylabel="")
    axis.set_title("Training positive rate by group")
    axis.legend(title="")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "training_subgroup_prevalence.png", dpi=180)
    plt.close()

    print(f"Data summary: {REPORTS_DIR / 'data_summary.json'}")
    print(f"Figures: {FIGURES_DIR}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    generate_eda(args.config)


if __name__ == "__main__":
    main()
