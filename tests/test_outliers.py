import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.preprocessing.outliers import OutlierCapper, build_outlier_step, build_report


@pytest.fixture
def train():
    return pd.DataFrame({
        "campaign": list(range(1, 101)),        # 1..100
        "age": [30] * 99 + [90],
        "y": ["no"] * 99 + ["yes"],
    })


def test_quantile_upper_cap(train):
    capper = OutlierCapper(columns={"campaign": (None, 0.9)}).fit(train)
    low, high = capper.bounds_["campaign"]
    assert low is None
    assert high == pytest.approx(train["campaign"].quantile(0.9))
    out = capper.transform(train)
    assert out["campaign"].max() == pytest.approx(high)
    assert out["campaign"].min() == 1          # нижняя граница не задана — не трогаем


def test_bounds_from_train_applied_to_test(train):
    """Порог считается по train; значения test не влияют на порог."""
    capper = OutlierCapper(columns={"campaign": (None, 0.9)}).fit(train)
    high = capper.bounds_["campaign"][1]
    test = pd.DataFrame({"campaign": [5, 500, 1000], "age": [30] * 3, "y": ["no"] * 3})
    out = capper.transform(test)
    assert out["campaign"].tolist() == [5, high, high]
    assert capper.bounds_["campaign"][1] == high  # transform не меняет пороги


def test_does_not_change_rows_or_other_columns(train):
    capper = OutlierCapper(columns={"campaign": (None, 0.9)}).fit(train)
    out = capper.transform(train)
    assert len(out) == len(train)
    assert out["age"].tolist() == train["age"].tolist()


def test_does_not_modify_input(train):
    before = train["campaign"].copy()
    OutlierCapper(columns={"campaign": (None, 0.5)}).fit_transform(train)
    pd.testing.assert_series_equal(train["campaign"], before)


def test_iqr_method(train):
    capper = OutlierCapper(columns={"age": (None, 1)}, method="iqr", iqr_k=1.5).fit(train)
    assert capper.bounds_["age"] == (None, 30.0)  # Q1 = Q3 = 30 → IQR = 0
    assert capper.transform(train)["age"].max() == 30


def test_count_capped(train):
    capper = OutlierCapper(columns={"campaign": (0.1, 0.9)}).fit(train)
    assert capper.count_capped(train)["campaign"] == 20  # 10 снизу + 10 сверху


def test_bad_method(train):
    with pytest.raises(ValueError):
        OutlierCapper(columns={"campaign": (None, 0.9)}, method="zscore").fit(train)


def test_missing_column(train):
    with pytest.raises(ValueError):
        OutlierCapper(columns={"salary": (None, 0.9)}).fit(train)


def test_build_outlier_step_from_config():
    cfg = {"outliers": {"method": "quantile", "iqr_k": 1.5, "columns": {"campaign": [None, 0.99]}}}
    name, capper = build_outlier_step(cfg)
    assert name == "outliers"
    assert capper.columns == {"campaign": (None, 0.99)}


def test_works_in_pipeline(train):
    pipe = Pipeline([build_outlier_step(
        {"outliers": {"method": "quantile", "iqr_k": 1.5, "columns": {"campaign": [None, 0.9]}}}
    )])
    out = pipe.fit_transform(train)
    assert out["campaign"].max() < 100


def test_report(train):
    capper = OutlierCapper(columns={"campaign": (None, 0.9)}).fit(train)
    report, bounds = build_report(train, train, capper)
    assert "Why `age` is not capped" in report
    assert bounds.loc[0, "column"] == "campaign"
