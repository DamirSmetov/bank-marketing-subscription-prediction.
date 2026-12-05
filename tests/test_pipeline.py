import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import load_config
from src.preprocessing.pipeline import build_preprocessor, feature_lists, make_encoder, make_scaler


def make_X(n: int, seed: int = 0) -> pd.DataFrame:
    """Синтетические признаки той же схемы, что у bank-additional-full.csv (без y)."""
    rng = np.random.default_rng(seed)
    cfg = load_config()
    X = pd.DataFrame({col: rng.normal(size=n) for col in cfg["numerical"]})
    X["age"] = rng.integers(18, 90, size=n)
    X["campaign"] = rng.integers(1, 40, size=n)
    X["pdays"] = rng.choice([999, 3, 6], size=n, p=[0.9, 0.05, 0.05])
    X["previous"] = rng.integers(0, 3, size=n)
    for col in cfg["categorical"]:
        X[col] = rng.choice(["a", "b", "unknown"], size=n)
    X["contact"] = rng.choice(["cellular", "telephone"], size=n)
    return X


def make_cfg(encoding="onehot", scaling="standard", unknown="keep"):
    return {
        "unknown_strategy": unknown,
        "unknown_per_column": {},
        "pdays_fill_value": -1,
        "outliers": {"method": "quantile", "iqr_k": 1.5, "columns": {"campaign": [None, 0.99]}},
        "encoding": {"method": encoding, "min_frequency": 0.001},
        "scaling": {"method": scaling},
    }


@pytest.fixture
def X_train():
    return make_X(300, seed=1)


@pytest.fixture
def X_test():
    return make_X(100, seed=2)


def test_feature_lists_exclude_duration():
    numerical, categorical = feature_lists()
    assert "duration" not in numerical
    assert "age" in numerical and "job" in categorical


def test_output_has_no_duration_and_no_nan(X_train, X_test):
    pre = build_preprocessor(make_cfg())
    tr = pre.fit_transform(X_train)
    te = pre.transform(X_test)
    assert "duration" not in tr.columns
    assert list(tr.columns) == list(te.columns)
    assert not tr.isna().any().any()
    assert not te.isna().any().any()


def test_flag_is_passed_through(X_train):
    tr = build_preprocessor(make_cfg()).fit_transform(X_train)
    assert set(tr["contacted_before"].unique()) <= {0, 1}


def test_standard_scaling_fitted_on_train(X_train):
    tr = build_preprocessor(make_cfg()).fit_transform(X_train)
    assert tr["age"].mean() == pytest.approx(0, abs=1e-9)
    assert tr["age"].std(ddof=0) == pytest.approx(1, abs=1e-9)


def test_onehot_binary_column_gives_one_feature(X_train):
    tr = build_preprocessor(make_cfg()).fit_transform(X_train)
    contact_cols = [c for c in tr.columns if c.startswith("contact_")]
    assert len(contact_cols) == 1


def test_unseen_category_in_test_does_not_fail(X_train, X_test):
    pre = build_preprocessor(make_cfg()).fit(X_train)
    X_test = X_test.copy()
    X_test.loc[X_test.index[0], "job"] = "astronaut"
    out = pre.transform(X_test)
    job_cols = [c for c in out.columns if c.startswith("job_")]
    assert out.loc[X_test.index[0], job_cols].sum() == 0


def test_rare_category_grouped():
    X = make_X(2000)
    X.loc[X.index[:2], "default"] = "yes"          # 2 из 2000 = 0.1% → реже порога 0.2%
    cfg = make_cfg()
    cfg["encoding"]["min_frequency"] = 0.002
    out = build_preprocessor(cfg).fit_transform(X)
    assert "default_yes" not in out.columns
    assert "default_infrequent_sklearn" in out.columns


def test_ordinal_encoding_for_trees(X_train):
    tr = build_preprocessor(make_cfg(encoding="ordinal", scaling="none")).fit_transform(X_train)
    assert "job" in tr.columns                     # одна колонка на признак
    assert tr["age"].max() > 1                     # без масштабирования


def test_nan_unknown_strategy_still_no_nan_after_encoding(X_train):
    tr = build_preprocessor(make_cfg(unknown="nan")).fit_transform(X_train)
    assert not tr.isna().any().any()


def test_works_with_model(X_train):
    y = pd.Series(np.arange(len(X_train)) % 2, index=X_train.index)
    model = Pipeline([("pre", build_preprocessor(make_cfg())), ("clf", LogisticRegression(max_iter=500))])
    model.fit(X_train, y)
    assert model.predict_proba(X_train).shape == (len(X_train), 2)


def test_bad_settings():
    with pytest.raises(ValueError):
        make_encoder("target")
    with pytest.raises(ValueError):
        make_scaler("log")
