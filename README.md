# ScreenWise ML

ScreenWise ML ranks people for follow-up diabetes screening when only a fixed share of
an incoming batch can be reviewed. It uses questionnaire and basic health indicators
from the UCI CDC Diabetes Health Indicators dataset. The output is a priority queue,
not a diabetes diagnosis or an individual risk estimate.

The default screening capacity is 20%. For a batch of 1,000 people, the application
selects the 200 highest scores for follow-up. This value is configurable.

## Results

Balanced LightGBM was selected using validation recall at 20% capacity. The final model
was refitted on the training and validation rows, then evaluated once on the 50,736-row
test set.

| Metric | Validation | Test |
|---|---:|---:|
| Recall at 20% capacity | 0.568 | 0.569 |
| Precision at 20% capacity | 0.396 | 0.397 |
| Lift over each split's positive rate | 2.84x | 2.85x |
| Average precision | 0.430 | 0.426 |
| ROC AUC | 0.827 | 0.826 |

The test queue contains 10,148 people and captures 4,025 of the 7,069 positive labels.
Its 39.7% precision is 2.85 times the 13.9% positive rate in the full test set. The
recall estimate has a 95% bootstrap interval of 0.560 to 0.580.
[Full metrics](reports/metrics.json) include all validation candidates and confidence
intervals.

## Architecture

```text
UCI dataset
└── Download and check data
    └── Stratified 60/20/20 split
        ├── Training ──> 3-fold CV ──> Candidate models ──> MLflow
        ├── Validation + candidate scores ──> Select model at 20% capacity
        └── Test

Selected model
└── Refit on training + validation
    └── Final evaluation on test
        └── Saved model bundle
            ├── Batch priority queue
            └── Drift and labelled-batch monitoring
```

## Findings

### Model comparison

Five model families were tested through eight balanced and unweighted settings. The
boosting models performed similarly, while all of them ranked ahead of logistic
regression under the selected validation rule.

![Validation model comparison](reports/figures/model_comparison.png)

### Capacity trade-off

Increasing capacity finds more positive labels but lowers precision. The 20% point is
the default operating example, not a medical cutoff.

![Recall and precision by screening capacity](reports/figures/capacity_tradeoff.png)

The exact values are in the [capacity table](reports/tables/capacity_curve.csv).

### Feature importance

General health, BMI, age, high blood pressure, and high cholesterol had the largest
permutation importance on the test sample. Importance shows how much the model depends
on a feature for ranking; it does not show that the feature causes diabetes.

![Permutation importance](reports/figures/permutation_importance.png)

The [feature table](reports/tables/permutation_importance.csv) contains all 18 inputs.

`Sex`, `Education`, and `Income` are excluded from model inputs. They remain available
for evaluation, alongside age bands, in the
[subgroup figure](reports/figures/subgroup_results.png) and
[subgroup table](reports/tables/subgroup_metrics.csv). The full
[precision-recall curve](reports/figures/test_precision_recall_curve.png) and numeric
[model comparison](reports/tables/model_comparison.csv) are also included.

## Method

- **Data:** 253,680 survey records, 21 source features, and no missing values.
- **Target:** `Diabetes_binary`, where `1` combines self-reported prediabetes and
  diabetes.
- **Model inputs:** 18 fields after excluding sex, education, and income.
- **Split:** 60% training, 20% validation, and 20% test, stratified by the target.
- **Candidates:** logistic regression, random forest, histogram gradient boosting,
  XGBoost, and LightGBM.
- **Selection:** highest validation recall at 20% capacity; average precision breaks a
  tie.
- **Final evaluation:** recall and precision at capacity, lift, average precision, ROC
  AUC, bootstrap intervals, subgroup results, and permutation importance.

The generated [data summary](reports/data_summary.json),
[target distribution](reports/figures/target_distribution.png), and
[training subgroup prevalence](reports/figures/training_subgroup_prevalence.png) record
the main data checks.

All model settings are in [configs/default.yaml](configs/default.yaml). Each candidate
is stored as a scikit-learn `Pipeline`, so the same model object is used during training
and batch prediction.

## Run locally

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
git clone https://github.com/DREW310/screenwise-ml.git
cd screenwise-ml
uv sync --extra training
uv run screenwise-data all
uv run screenwise-eda
uv run screenwise-train
```

The data files, trained model, and local MLflow database are generated on the machine
and excluded from Git.

### Track experiments

Training records one MLflow run for every candidate and a final run for the selected
model.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://127.0.0.1:5000` after the server starts.

### Score a batch

The input CSV must contain the 18 model fields listed in
[constants.py](src/screenwise_ml/constants.py). Extra columns are preserved so the
output can be joined back to its source.

```bash
uv run screenwise-predict input.csv priorities.csv --capacity 0.20
```

The output adds:

- `priority_score`: score used to order the batch
- `priority_rank`: rank within the batch
- `prioritize_for_screening`: `1` for rows inside the capacity limit
- `model_version`: version stored with the trained model

### Monitor a new batch

```bash
uv run screenwise-monitor input.csv monitoring.json
```

The report compares the new score distribution with the validation reference using
population stability index. If `Diabetes_binary` is present, it also reports the
observed capacity metrics.

### Run with Docker

The image contains the prediction and monitoring commands. Training dependencies and
the model file stay outside the image.

```bash
docker build -t screenwise-ml .
docker run --rm \
  -v "$(pwd)/artifacts:/work/artifacts" \
  -v "$(pwd)/input.csv:/work/input.csv:ro" \
  -v "$(pwd)/output:/work/output" \
  screenwise-ml screenwise-predict \
  /work/input.csv /work/output/priorities.csv \
  --model /work/artifacts/screenwise_model.joblib
```

## Project structure

```text
configs/default.yaml          model, split, and capacity settings
src/screenwise_ml/data.py     data download, checks, and splits
src/screenwise_ml/eda.py      data summary and training-data figures
src/screenwise_ml/models.py   candidate model pipelines
src/screenwise_ml/train.py    training, selection, and final evaluation
src/screenwise_ml/evaluation.py
                              capacity metrics and subgroup evaluation
src/screenwise_ml/predict.py  batch priority queue command
src/screenwise_ml/monitor.py  score drift and observed performance
reports/                      generated results committed for review
tests/                        data, metrics, model, and batch-flow tests
```

## Quality checks

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run pytest
```

The same commands run in GitHub Actions for every push and pull request.

## Data and limitations

The [UCI CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
dataset is based on population survey data rather than hospital records. The target is
self-reported and combines prediabetes with diabetes. The data has no respondent ID or
time field, so this project does not test performance across hospitals or future time
periods.

The 20% capacity is a workload scenario. Use in a real screening program would require
local data, an agreed follow-up capacity, privacy review, and continued outcome
monitoring. Dataset DOI: `10.24432/C53919`.
