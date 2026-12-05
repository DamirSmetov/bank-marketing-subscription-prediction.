"""Очистка данных: дубликаты, 'unknown', pdays = 999 (EPIC 2, #10–#11).

Запуск:  python -m src.preprocessing.cleaning
Результат: data/interim/bank_clean.csv и печать сводки.

Дубликаты удаляются функцией drop_duplicates() ДО разбиения на train/test,
потому что она убирает строки и из X, и из y.
Остальное — sklearn-трансформеры: fit() вызывается только на train,
поэтому всё, что они «выучивают» (например, моду), не подглядывает в test.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw

UNKNOWN = "unknown"
PDAYS_NOT_CONTACTED = 999
STRATEGIES = ("keep", "mode", "nan")


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Удаляет полные дубликаты строк, оставляя первое вхождение.

    Порядок строк (время) сохраняется, индекс не сбрасывается — по нему видно,
    какие строки были удалены.
    """
    mask = df.duplicated(keep="first")
    return df.loc[~mask], int(mask.sum())


class PdaysTransformer(BaseEstimator, TransformerMixin):
    """Разделяет pdays на флаг и значение.

    pdays = 999 значит «в прошлой кампании не связывались». Как число это использовать
    нельзя: модель решит, что 999 дней — это «очень давно». Поэтому:
      - contacted_before = 1, если pdays != 999, иначе 0;
      - pdays: 999 заменяется на fill_value (по умолчанию -1).
    Трансформер ничего не учит на данных, поэтому утечки нет.
    """

    def __init__(self, fill_value: float = -1):
        self.fill_value = fill_value

    def fit(self, X: pd.DataFrame, y=None):
        if "pdays" not in X.columns:
            raise ValueError("В данных нет колонки pdays")
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        not_contacted = X["pdays"] == PDAYS_NOT_CONTACTED
        X["contacted_before"] = (~not_contacted).astype(int)
        X.loc[not_contacted, "pdays"] = self.fill_value
        return X

    def get_feature_names_out(self, input_features=None):
        return [*self.feature_names_in_, "contacted_before"]


class UnknownHandler(BaseEstimator, TransformerMixin):
    """Обработка значения 'unknown' в категориальных колонках.

    strategy:
      - "keep": оставить 'unknown' отдельной категорией;
      - "mode": заменить на самое частое значение (без учёта 'unknown'), посчитанное на fit;
      - "nan":  заменить на NaN.
    per_column: словарь {колонка: стратегия}, переопределяет общую стратегию.
    """

    def __init__(self, columns=None, strategy: str = "keep", per_column: dict | None = None):
        self.columns = columns
        self.strategy = strategy
        self.per_column = per_column

    def _strategy_for(self, col: str) -> str:
        return (self.per_column or {}).get(col, self.strategy)

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.columns if self.columns is not None else load_config()["categorical"]
        for col in cols:
            if self._strategy_for(col) not in STRATEGIES:
                raise ValueError(f"Неизвестная стратегия для {col}: {self._strategy_for(col)}")
        self.columns_ = [c for c in cols if c in X.columns]
        self.modes_ = {}
        for col in self.columns_:
            if self._strategy_for(col) == "mode":
                known = X.loc[X[col] != UNKNOWN, col]
                self.modes_[col] = known.mode().iloc[0]
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.columns_:
            strategy = self._strategy_for(col)
            is_unknown = X[col] == UNKNOWN
            if strategy == "mode":
                X.loc[is_unknown, col] = self.modes_[col]
            elif strategy == "nan":
                X[col] = X[col].where(~is_unknown)
        return X

    def get_feature_names_out(self, input_features=None):
        return list(self.feature_names_in_)


def build_cleaning_steps(cfg: dict | None = None) -> list:
    """Шаги очистки для sklearn Pipeline, с параметрами из configs/preprocessing.yaml."""
    cfg = cfg or load_config("preprocessing.yaml")
    return [
        ("unknown", UnknownHandler(strategy=cfg["unknown_strategy"],
                                   per_column=cfg.get("unknown_per_column") or {})),
        ("pdays", PdaysTransformer(fill_value=cfg["pdays_fill_value"])),
    ]


def main() -> pd.DataFrame:
    cfg = load_config("preprocessing.yaml")
    df = load_raw()

    removed = 0
    if cfg["drop_duplicates"]:
        df, removed = drop_duplicates(df)

    # На полном датасете применяем только то, что ничего не учит (keep + pdays).
    # Стратегия "mode" выучивается на train внутри общего pipeline.
    clean = PdaysTransformer(cfg["pdays_fill_value"]).fit_transform(df)

    out = PROJECT_ROOT / "data" / "interim" / "bank_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False)

    print(f"Removed duplicates: {removed}; rows left: {len(clean)}")
    print(f"contacted_before = 1: {int(clean['contacted_before'].sum())} rows")
    print(f"Saved: {out}")
    return clean


if __name__ == "__main__":
    main()
