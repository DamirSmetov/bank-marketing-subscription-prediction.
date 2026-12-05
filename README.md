# bank-marketing-subscription-prediction.

Predicting term-deposit subscription (`y`) on the UCI Bank Marketing dataset (`bank-additional-full.csv`).

## Data

Put the raw file at `data/raw/bank-additional-full.csv` (not committed; `data/raw/` is git-ignored).

## Exploratory analysis (DA workstream)

Run from the repository root:

| Task | Command | Main outputs |
|---|---|---|
| DA-01 Dataset profile | `python -m src.analysis.dataset_profiling` | `reports/findings/dataset_profile.md`, `reports/tables/dataset_profile.csv` |
| DA-02 Target imbalance | `python -m src.analysis.target_distribution` | `reports/findings/target_imbalance.md` |
| DA-03 Data dictionary | — | `docs/data_dictionary.md` |
| DA-04 Numerical distributions | `python -m src.analysis.numerical_eda` | `reports/findings/numerical_eda.md`, `reports/figures/numerical_distributions/`, `reports/tables/numerical_summary.csv` |
| DA-05 Categorical distributions | `python -m src.analysis.categorical_eda` | `reports/findings/categorical_eda.md`, `reports/figures/categorical_distributions/`, `reports/tables/categorical_*.csv` |
| DA-06 Economic indicators | `python -m src.analysis.economic_analysis` | `reports/findings/economic_analysis.md`, `reports/figures/economic_correlations.png`, `reports/tables/economic_*.csv` |
| DA-07 Customer segments | `python -m src.analysis.customer_segments` | `reports/findings/customer_segments.md`, `reports/figures/customer_segments/`, `reports/tables/customer_segments.csv` |

`src/analysis/time_utils.py` derives the call year from row order (the file is sorted by date; a new year starts when the month goes backwards). The year is an analysis helper for time-based checks, **not** a model feature.

## Tests

```bash
pytest
```

Tests use synthetic data only, so they run without the raw CSV.

## Data pipeline (DE workstream)

Setup:

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

| Task | Command | Main outputs |
|---|---|---|
| DE-01 Raw data loader | `python -m src.data.load` | `src/data/load.py`, `configs/data.yaml` |

`configs/data.yaml` lists numerical/categorical features, the target and leakage columns.
`duration` is known only after the call, so it is excluded from the main pre-call model.
| DE-02 Data quality | `python -m src.data.quality` | `reports/findings/data_quality.md`, `reports/tables/data_quality.csv` |
| DE-03 Cleaning (duplicates, unknown, pdays) | `python -m src.preprocessing.cleaning` | `src/preprocessing/cleaning.py`, `configs/preprocessing.yaml`, `data/interim/bank_clean.csv` (not committed) |
| DE-04 Outlier treatment | `python -m src.preprocessing.outliers` | `reports/findings/outlier_treatment.md`, `reports/tables/outlier_bounds.csv` |
| DE-05 Encoding + scaling (full preprocessor) | `python -m src.preprocessing.pipeline` | `src/preprocessing/pipeline.py`, `reports/tables/feature_names.csv`, `models/preprocessor.joblib` (not committed) |
