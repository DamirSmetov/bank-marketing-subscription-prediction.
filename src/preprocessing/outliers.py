"""Обработка выбросов: ограничение (capping / winsorizing) по порогам из train (EPIC 2, #12).

Запуск:  python -m src.preprocessing.outliers
Результат: reports/findings/outlier_treatment.md и reports/tables/outlier_bounds.csv

Пороги выучиваются в fit() только на train, а в transform() применяются к любым данным.
Строки не удаляются — значения за порогом заменяются на сам порог.
"""
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw
from src.preprocessing.cleaning import drop_duplicates

METHODS = ("quantile", "iqr")


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Ограничивает значения числовых колонок порогами, посчитанными на train.

    columns: {колонка: (нижний_квантиль | None, верхний_квантиль | None)}.
      Для method="quantile" числа — это квантили (например 0.99).
      Для method="iqr" числа игнорируются, важно только None/не None:
      None означает «эту сторону не ограничивать».
    """

    def __init__(self, columns: dict | None = None, method: str = "quantile", iqr_k: float = 1.5):
        self.columns = columns
        self.method = method
        self.iqr_k = iqr_k

    def fit(self, X: pd.DataFrame, y=None):
        if self.method not in METHODS:
            raise ValueError(f"method должен быть одним из {METHODS}, получено: {self.method}")
        columns = self.columns or {}
        missing = [c for c in columns if c not in X.columns]
        if missing:
            raise ValueError(f"В данных нет колонок: {missing}")

        self.bounds_ = {}
        for col, (low_q, high_q) in columns.items():
            s = X[col]
            if self.method == "quantile":
                low = s.quantile(low_q) if low_q is not None else None
                high = s.quantile(high_q) if high_q is not None else None
            else:
                q1, q3 = s.quantile([0.25, 0.75])
                iqr = q3 - q1
                low = q1 - self.iqr_k * iqr if low_q is not None else None
                high = q3 + self.iqr_k * iqr if high_q is not None else None
            self.bounds_[col] = (low, high)
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, (low, high) in self.bounds_.items():
            X[col] = X[col].clip(lower=low, upper=high)
        return X

    def count_capped(self, X: pd.DataFrame) -> dict:
        """Сколько значений будет изменено в каждой колонке."""
        counts = {}
        for col, (low, high) in self.bounds_.items():
            below = (X[col] < low).sum() if low is not None else 0
            above = (X[col] > high).sum() if high is not None else 0
            counts[col] = int(below + above)
        return counts

    def get_feature_names_out(self, input_features=None):
        return list(self.feature_names_in_)


def build_outlier_step(cfg: dict | None = None) -> tuple[str, OutlierCapper]:
    """Шаг для sklearn Pipeline с параметрами из configs/preprocessing.yaml."""
    cfg = (cfg or load_config("preprocessing.yaml"))["outliers"]
    columns = {col: tuple(qs) for col, qs in (cfg.get("columns") or {}).items()}
    return "outliers", OutlierCapper(columns=columns, method=cfg["method"], iqr_k=cfg["iqr_k"])


# --- Отчёт -----------------------------------------------------------------

def _share_above(df: pd.DataFrame, col: str, value: float) -> tuple[float, float]:
    """Доля строк выше value и доля подписок среди них (в %)."""
    mask = df[col] > value
    share = 100 * mask.mean()
    rate = 100 * (df.loc[mask, "y"] == "yes").mean() if mask.any() else float("nan")
    return round(share, 2), round(rate, 1)


def build_report(train: pd.DataFrame, test: pd.DataFrame, capper: OutlierCapper) -> tuple[str, pd.DataFrame]:
    capped_train = capper.count_capped(train)
    capped_test = capper.count_capped(test)
    rows = [{"column": col, "lower": low, "upper": high,
             "capped_train": capped_train[col], "capped_test": capped_test[col]}
            for col, (low, high) in capper.bounds_.items()]
    bounds = pd.DataFrame(rows)

    # Почему age не ограничиваем: порог 99% train сильно отличается в test
    age_q99 = train["age"].quantile(0.99)
    age_tr = _share_above(train, "age", age_q99)
    age_te = _share_above(test, "age", age_q99)
    camp_high = capper.bounds_.get("campaign", (None, None))[1]
    camp_rate = _share_above(train, "campaign", camp_high)[1] if camp_high is not None else "n/a"

    table = "\n".join(
        ["| column | lower | upper | capped in train | capped in test |", "|---|---|---|---|---|"]
        + [f"| {r.column} | {r.lower} | {r.upper} | {r.capped_train} | {r.capped_test} |"
           for r in bounds.itertuples()]
    )
    report = f"""# Outlier Treatment

Method: **{capper.method}** capping. Thresholds are fitted on the train part only and then applied
to the test part. Rows are never removed: values beyond a threshold are replaced by the threshold.

For this report the data (after removing duplicates) is split chronologically: first 80% = train
({len(train)} rows), last 20% = test ({len(test)} rows). The final split is defined in the ML part.

## Applied thresholds

{table}

## Decisions by column

| Column | Decision | Reason |
|---|---|---|
| `campaign` | cap at the 99th percentile of train | long right tail (max {train['campaign'].max()}); only {camp_rate}% of clients above the threshold subscribe, so extreme values add no information |
| `age` | **no capping** | all values (17–98) are valid; see the time shift below |
| `previous` | no capping | only 0–7, small integer counter |
| `pdays` | no capping | 999 is handled as a flag in #10 |
| `duration` | not used in the main model | leakage (#15) |
| macro indicators | no capping | one value per month, no errors |

## Why `age` is not capped

The 99th percentile of `age` on train is **{age_q99:.0f}**.

| Part | Share of clients older than {age_q99:.0f} | Subscription rate among them |
|---|---|---|
| train | {age_tr[0]}% | {age_tr[1]}% |
| test | {age_te[0]}% | {age_te[1]}% |

In the later period the bank calls many more older clients, and they subscribe often.
Capping `age` at the train threshold would merge all of them into one value and destroy this signal.
"""
    return report, bounds


def main(out_dir: Path | None = None) -> pd.DataFrame:
    out_dir = Path(out_dir) if out_dir else PROJECT_ROOT / "reports"
    (out_dir / "findings").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    df, _ = drop_duplicates(load_raw())
    n_train = int(len(df) * 0.8)
    train, test = df.iloc[:n_train], df.iloc[n_train:]

    _, capper = build_outlier_step()
    capper.fit(train)
    report, bounds = build_report(train, test, capper)

    (out_dir / "findings" / "outlier_treatment.md").write_text(report, encoding="utf-8")
    bounds.to_csv(out_dir / "tables" / "outlier_bounds.csv", index=False)
    print(bounds.to_string(index=False))
    print(f"Saved: {out_dir / 'findings' / 'outlier_treatment.md'}")
    return bounds


if __name__ == "__main__":
    main()
