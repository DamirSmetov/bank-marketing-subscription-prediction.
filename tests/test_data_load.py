import pandas as pd
import pytest

from src.config import load_config
from src.data.load import SchemaError, load_raw, split_xy, validate_schema


@pytest.fixture
def sample_df():
    """Маленький синтетический датасет с той же схемой, что и bank-additional-full.csv."""
    cfg = load_config()
    n = 6
    data = {col: [1.0] * n for col in cfg["numerical"]}
    data.update({col: ["unknown"] * n for col in cfg["categorical"]})
    data["pdays"] = [999, 999, 3, 999, 6, 999]
    data["y"] = ["no", "no", "yes", "no", "yes", "no"]
    return pd.DataFrame(data)


@pytest.fixture
def sample_csv(tmp_path, sample_df):
    path = tmp_path / "bank.csv"
    sample_df.to_csv(path, sep=";", index=False)
    return path


def test_load_raw_reads_semicolon_csv(sample_csv, sample_df):
    df = load_raw(sample_csv)
    assert df.shape == sample_df.shape
    assert list(df.columns) == list(sample_df.columns)


def test_load_raw_keeps_row_order(sample_csv):
    df = load_raw(sample_csv)
    assert df["pdays"].tolist() == [999, 999, 3, 999, 6, 999]


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.csv")


def test_split_xy(sample_df):
    X, y = split_xy(sample_df)
    assert "y" not in X.columns
    assert y.tolist() == [0, 0, 1, 0, 1, 0]


def test_missing_column_raises(sample_df):
    with pytest.raises(SchemaError):
        validate_schema(sample_df.drop(columns=["age"]))


def test_extra_column_raises(sample_df):
    with pytest.raises(SchemaError):
        validate_schema(sample_df.assign(extra=1))


def test_non_numeric_column_raises(sample_df):
    with pytest.raises(SchemaError):
        validate_schema(sample_df.assign(age="old"))


def test_bad_target_raises(sample_df):
    bad = sample_df.copy()
    bad.loc[0, "y"] = "maybe"
    with pytest.raises(SchemaError):
        validate_schema(bad)
