from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_config


class SchemaError(ValueError):
    """Файл не совпадает с ожидаемой схемой."""


def load_raw(path: str | Path | None = None, validate: bool = True) -> pd.DataFrame:
    """Загружает bank-additional-full.csv без изменений.

    Порядок строк сохраняется: данные упорядочены по времени (май 2008 – ноябрь 2010),
    это нужно для хронологического разбиения.
    """
    cfg = load_config()
    path = Path(path) if path else PROJECT_ROOT / cfg["raw_path"]
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Скачайте bank-additional.zip с UCI "
            "и положите bank-additional-full.csv в data/raw/."
        )

    df = pd.read_csv(path, sep=cfg["separator"])
    if validate:
        validate_schema(df, cfg)
    return df


def validate_schema(df: pd.DataFrame, cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    expected = set(cfg["numerical"]) | set(cfg["categorical"]) | {cfg["target"]}

    missing = expected - set(df.columns)
    extra = set(df.columns) - expected
    if missing or extra:
        raise SchemaError(f"Колонки не совпадают. Нет: {sorted(missing)}, лишние: {sorted(extra)}")

    non_numeric = [c for c in cfg["numerical"] if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise SchemaError(f"Ожидались числовые колонки: {non_numeric}")

    labels = set(df[cfg["target"]].unique())
    if not labels <= {"yes", "no"}:
        raise SchemaError(f"Неожиданные значения target: {labels}")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Отделяет признаки от target; target кодируется в 0/1."""
    cfg = load_config()
    y = (df[cfg["target"]] == cfg["positive_label"]).astype(int).rename("y")
    X = df.drop(columns=[cfg["target"]])
    return X, y


if __name__ == "__main__":
    data = load_raw()
    X, y = split_xy(data)
    print(f"Загружено: {data.shape[0]} строк, колонок: {data.shape[1]}")
    print(f"Доля подписок (y=1): {y.mean():.2%}")
