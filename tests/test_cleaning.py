import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.preprocessing.cleaning import (
    PdaysTransformer,
    UnknownHandler,
    build_cleaning_steps,
    drop_duplicates,
)


@pytest.fixture
def df():
    return pd.DataFrame({
        "job": ["admin.", "unknown", "admin.", "technician", "unknown"],
        "marital": ["married", "single", "unknown", "married", "married"],
        "pdays": [999, 3, 999, 0, 999],
        "previous": [0, 1, 1, 2, 0],
    })


# --- drop_duplicates -------------------------------------------------------

def test_drop_duplicates_keeps_first_and_order():
    data = pd.DataFrame({"a": [1, 2, 1, 3, 2], "y": ["no", "yes", "no", "no", "yes"]})
    out, removed = drop_duplicates(data)
    assert removed == 2
    assert out.index.tolist() == [0, 1, 3]


def test_drop_duplicates_keeps_different_target():
    data = pd.DataFrame({"a": [1, 1], "y": ["no", "yes"]})
    out, removed = drop_duplicates(data)
    assert removed == 0
    assert len(out) == 2


# --- PdaysTransformer ------------------------------------------------------

def test_pdays_flag_and_fill(df):
    out = PdaysTransformer(fill_value=-1).fit_transform(df)
    assert out["contacted_before"].tolist() == [0, 1, 0, 1, 0]
    assert out["pdays"].tolist() == [-1, 3, -1, 0, -1]
    assert (out["pdays"] != 999).all()


def test_pdays_does_not_change_input(df):
    PdaysTransformer().fit_transform(df)
    assert df["pdays"].tolist() == [999, 3, 999, 0, 999]


def test_pdays_feature_names(df):
    t = PdaysTransformer().fit(df)
    assert t.get_feature_names_out()[-1] == "contacted_before"


def test_pdays_requires_column():
    with pytest.raises(ValueError):
        PdaysTransformer().fit(pd.DataFrame({"a": [1]}))


# --- UnknownHandler --------------------------------------------------------

def test_unknown_keep(df):
    out = UnknownHandler(columns=["job", "marital"], strategy="keep").fit_transform(df)
    pd.testing.assert_frame_equal(out, df)


def test_unknown_nan(df):
    out = UnknownHandler(columns=["job"], strategy="nan").fit_transform(df)
    assert out["job"].isna().sum() == 2
    assert (out["marital"] == "unknown").sum() == 1  # колонка не в списке — не трогаем


def test_unknown_mode_ignores_unknown_itself():
    train = pd.DataFrame({"job": ["unknown", "unknown", "unknown", "admin."]})
    out = UnknownHandler(columns=["job"], strategy="mode").fit_transform(train)
    assert out["job"].tolist() == ["admin."] * 4


def test_unknown_mode_learned_on_train_only(df):
    """Мода берётся из train, а не из test — нет утечки."""
    train = df.iloc[:3]   # job: admin., unknown, admin. → мода admin.
    test = pd.DataFrame({"job": ["unknown", "technician", "technician"],
                         "marital": ["married"] * 3, "pdays": [999] * 3, "previous": [0] * 3})
    handler = UnknownHandler(columns=["job"], strategy="mode").fit(train)
    assert handler.transform(test)["job"].tolist() == ["admin.", "technician", "technician"]


def test_unknown_per_column(df):
    out = UnknownHandler(columns=["job", "marital"], strategy="keep",
                         per_column={"marital": "mode"}).fit_transform(df)
    assert (out["job"] == "unknown").sum() == 2
    assert (out["marital"] == "unknown").sum() == 0


def test_unknown_bad_strategy(df):
    with pytest.raises(ValueError):
        UnknownHandler(columns=["job"], strategy="magic").fit(df)


# --- pipeline --------------------------------------------------------------

def test_cleaning_steps_work_in_pipeline(df):
    cfg = {"unknown_strategy": "nan", "unknown_per_column": {}, "pdays_fill_value": -1}
    pipe = Pipeline(build_cleaning_steps(cfg))
    out = pipe.fit_transform(df)
    assert "contacted_before" in out.columns
    assert pd.isna(out.loc[1, "job"])
