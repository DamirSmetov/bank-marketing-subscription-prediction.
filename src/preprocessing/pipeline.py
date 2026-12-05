"""Полный preprocessing pipeline (EPIC 2, #13–#14).

Запуск:  python -m src.preprocessing.pipeline
Результат: reports/tables/feature_names.csv и models/preprocessor.joblib (не в git)

Как использовать в ML-части:
    from src.preprocessing.pipeline import build_preprocessor
    pre = build_preprocessor()                    # настройки из configs/preprocessing.yaml
    X_train_t = pre.fit_transform(X_train)        # fit — ТОЛЬКО на train
    X_test_t = pre.transform(X_test)

    # или сразу вместе с моделью:
    model = Pipeline([("pre", build_preprocessor()), ("clf", LogisticRegression())])

Перед этим из данных нужно убрать дубликаты (cleaning.drop_duplicates) и отделить y (split_xy).
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw, split_xy
from src.preprocessing.cleaning import build_cleaning_steps, drop_duplicates
from src.preprocessing.outliers import build_outlier_step

SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}

# Колонки, которые появляются внутри pipeline и уже имеют вид 0/1 — их не масштабируем
BINARY_FLAGS = ["contacted_before"]


def make_encoder(method: str = "onehot", min_frequency: float | None = 0.001):
    """Кодировщик категорий. Неизвестные в test категории не ломают pipeline."""
    if method == "onehot":
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            drop="if_binary",          # contact: cellular/telephone → одна колонка
            sparse_output=False,
        )
    if method == "ordinal":
        return OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            min_frequency=min_frequency,
        )
    raise ValueError(f"Неизвестный метод кодирования: {method}")


def make_scaler(method: str = "standard"):
    if method == "none":
        return "passthrough"
    if method not in SCALERS:
        raise ValueError(f"Неизвестный метод масштабирования: {method}")
    return SCALERS[method]()


def feature_lists(data_cfg: dict | None = None) -> tuple[list[str], list[str]]:
    """Числовые и категориальные признаки модели — без утечки (duration)."""
    data_cfg = data_cfg or load_config()
    leakage = set(data_cfg["leakage_columns"])
    numerical = [c for c in data_cfg["numerical"] if c not in leakage]
    categorical = [c for c in data_cfg["categorical"] if c not in leakage]
    return numerical, categorical


def build_column_transformer(numerical, categorical, encoding="onehot",
                             min_frequency=0.001, scaling="standard") -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", make_scaler(scaling), numerical),
            ("cat", make_encoder(encoding, min_frequency), categorical),
            ("flags", "passthrough", BINARY_FLAGS),
        ],
        remainder="drop",                      # всё остальное (в т.ч. duration) не попадает в модель
        verbose_feature_names_out=False,
    )


def build_preprocessor(cfg: dict | None = None, data_cfg: dict | None = None) -> Pipeline:
    """Собирает весь preprocessing: unknown → pdays → выбросы → кодирование + масштабирование.

    Возвращает sklearn Pipeline, у которого fit() вызывается только на train.
    Выход — pandas DataFrame с понятными именами колонок.
    """
    cfg = cfg or load_config("preprocessing.yaml")
    numerical, categorical = feature_lists(data_cfg)
    columns = build_column_transformer(
        numerical,
        categorical,
        encoding=cfg["encoding"]["method"],
        min_frequency=cfg["encoding"]["min_frequency"],
        scaling=cfg["scaling"]["method"],
    )
    pipe = Pipeline([
        *build_cleaning_steps(cfg),
        build_outlier_step(cfg),
        ("columns", columns),
    ])
    return pipe.set_output(transform="pandas")


def main() -> pd.DataFrame:
    df, _ = drop_duplicates(load_raw())
    X, y = split_xy(df)

    # Демонстрационное хронологическое разбиение 80/20 (финальный split — в ML-части)
    n_train = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]

    pre = build_preprocessor()
    X_train_t = pre.fit_transform(X_train)
    X_test_t = pre.transform(X_test)

    assert list(X_train_t.columns) == list(X_test_t.columns)
    assert not X_train_t.isna().any().any() and not X_test_t.isna().any().any()
    assert "duration" not in X_train_t.columns

    names = pd.DataFrame({"feature": X_train_t.columns})
    out_table = PROJECT_ROOT / "reports" / "tables" / "feature_names.csv"
    out_table.parent.mkdir(parents=True, exist_ok=True)
    names.to_csv(out_table, index=False)

    out_model = PROJECT_ROOT / "models" / "preprocessor.joblib"
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, out_model)

    print(f"Train: {X_train.shape} -> {X_train_t.shape}")
    print(f"Test:  {X_test.shape} -> {X_test_t.shape}")
    print(f"Features: {X_train_t.shape[1]} (saved to {out_table})")
    print(f"Preprocessor saved to {out_model}")
    return X_train_t


if __name__ == "__main__":
    main()
