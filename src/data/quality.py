"""Проверка качества сырых данных (EPIC 2, #9).

Запуск:  python -m src.data.quality
Результат: reports/findings/data_quality.md и reports/tables/data_quality.csv
"""
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw

UNKNOWN = "unknown"
PDAYS_NOT_CONTACTED = 999
RARE_SHARE = 0.001  # категория реже 0.1% строк считается редкой

# Допустимые диапазоны (по описанию датасета на UCI и здравому смыслу)
VALID_RANGES = {
    "age": (17, 100),
    "duration": (0, None),
    "campaign": (1, None),
    "pdays": (0, PDAYS_NOT_CONTACTED),
    "previous": (0, None),
}


def column_summary(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Сводка по каждой колонке: тип, пропуски, unknown, число уникальных значений."""
    rows = []
    for col in df.columns:
        s = df[col]
        n_unknown = int((s == UNKNOWN).sum()) if col in cfg["categorical"] else 0
        rows.append({
            "column": col,
            "group": ("target" if col == cfg["target"]
                      else "numerical" if col in cfg["numerical"] else "categorical"),
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "n_unknown": n_unknown,
            "pct_unknown": round(100 * n_unknown / len(s), 2),
            "n_unique": int(s.nunique()),
        })
    return pd.DataFrame(rows)


def duplicate_check(df: pd.DataFrame, target: str) -> dict:
    """Полные дубликаты и дубликаты по признакам с разным target (конфликтные метки)."""
    features = df.drop(columns=[target])
    dup_rows = int(df.duplicated().sum())
    dup_features = int(features.duplicated().sum())
    return {
        "full_duplicates": dup_rows,
        "feature_duplicates": dup_features,
        "conflicting_labels": dup_features - dup_rows,
        "duplicate_index": df.index[df.duplicated(keep=False)].tolist(),
    }


def range_check(df: pd.DataFrame) -> pd.DataFrame:
    """Количество значений за пределами допустимых диапазонов."""
    rows = []
    for col, (low, high) in VALID_RANGES.items():
        s = df[col]
        below = int((s < low).sum()) if low is not None else 0
        above = int((s > high).sum()) if high is not None else 0
        rows.append({"column": col, "min": s.min(), "max": s.max(),
                     "allowed": f"[{low}, {high if high is not None else '∞'}]",
                     "n_out_of_range": below + above})
    return pd.DataFrame(rows)


def pdays_consistency(df: pd.DataFrame) -> dict:
    """Согласованность pdays / previous / poutcome.

    pdays=999 означает «раньше не звонили», но у части клиентов при этом previous>0:
    значит 999 — это не «число дней», а пропуск/флаг, и использовать его как число нельзя.
    """
    not_contacted = df["pdays"] == PDAYS_NOT_CONTACTED
    return {
        "pdays_999": int(not_contacted.sum()),
        "pdays_999_pct": round(100 * not_contacted.mean(), 2),
        "pdays_999_but_previous_gt_0": int((not_contacted & (df["previous"] > 0)).sum()),
        "poutcome_nonexistent": int((df["poutcome"] == "nonexistent").sum()),
        "nonexistent_matches_previous_0": bool(
            ((df["poutcome"] == "nonexistent") == (df["previous"] == 0)).all()
        ),
    }


def rare_categories(df: pd.DataFrame, cfg: dict, share: float = RARE_SHARE) -> pd.DataFrame:
    """Категории, которые встречаются реже заданной доли строк."""
    rows = []
    for col in cfg["categorical"]:
        counts = df[col].value_counts()
        for value, n in counts[counts < share * len(df)].items():
            rows.append({"column": col, "value": value, "count": int(n)})
    return pd.DataFrame(rows, columns=["column", "value", "count"])


def iqr_outliers(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Число выбросов по правилу 1.5·IQR (только для информации, обработка — в #12)."""
    rows = []
    for col in cfg["numerical"]:
        s = df[col]
        if col == "pdays":
            s = s[s != PDAYS_NOT_CONTACTED]  # 999 — флаг, а не значение
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        n = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        rows.append({"column": col, "n_outliers": n, "pct_outliers": round(100 * n / len(df), 2)})
    return pd.DataFrame(rows)


def run_quality_checks(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    target = cfg["target"]
    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "target_rate": round(100 * (df[target] == cfg["positive_label"]).mean(), 2),
        "summary": column_summary(df, cfg),
        "duplicates": duplicate_check(df, target),
        "ranges": range_check(df),
        "pdays": pdays_consistency(df),
        "rare": rare_categories(df, cfg),
        "outliers": iqr_outliers(df, cfg),
    }


def _md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def build_report(res: dict) -> str:
    s = res["summary"]
    unk = s[s["n_unknown"] > 0].sort_values("n_unknown", ascending=False)
    d, p = res["duplicates"], res["pdays"]
    total_missing = int(s["n_missing"].sum())

    lines = [
        "# Data Quality Report",
        "",
        f"Dataset: `bank-additional-full.csv` — {res['n_rows']} rows, {res['n_cols']} columns. "
        f"Positive class (`y = yes`): {res['target_rate']}%.",
        "",
        "## 1. Missing values",
        "",
        f"Explicit missing values (NaN): **{total_missing}**. "
        "Missing information is encoded instead as the category `unknown` and as `pdays = 999`.",
        "",
        "### `unknown` in categorical columns",
        "",
        _md_table(unk[["column", "n_unknown", "pct_unknown"]]),
        "",
        "## 2. `pdays = 999`, `previous`, `poutcome`",
        "",
        f"- `pdays = 999` (client not contacted in a previous campaign): **{p['pdays_999']}** rows "
        f"({p['pdays_999_pct']}%).",
        f"- Rows with `pdays = 999` but `previous > 0`: **{p['pdays_999_but_previous_gt_0']}**. "
        "So 999 is a flag, not a number of days.",
        f"- `poutcome = nonexistent`: {p['poutcome_nonexistent']} rows; matches `previous = 0` exactly: "
        f"**{p['nonexistent_matches_previous_0']}**.",
        "",
        "## 3. Duplicates",
        "",
        f"- Full duplicate rows: **{d['full_duplicates']}**.",
        f"- Duplicates by features with a different target (conflicting labels): **{d['conflicting_labels']}**.",
        "- Duplicate pairs sit next to each other in time order; there is no client ID, "
        "so they may be two different clients with identical attributes.",
        "",
        "## 4. Value ranges",
        "",
        _md_table(res["ranges"]),
        "",
        "## 5. Rare categories (< 0.1% of rows)",
        "",
        _md_table(res["rare"]) if len(res["rare"]) else "None.",
        "",
        "## 6. Outliers (1.5·IQR rule, information only)",
        "",
        _md_table(res["outliers"]),
        "",
        "`pdays` is computed without the 999 flag. Macroeconomic columns take few distinct values "
        "(one per month), so IQR outliers there are not errors.",
        "",
        "## 7. Decisions for the preprocessing pipeline",
        "",
        "| Issue | Decision | Task |",
        "|---|---|---|",
        "| `unknown` in categoricals | keep as a separate category (it carries signal) | #10 |",
        "| `pdays = 999` | add flag `contacted_before`, replace 999 so it is not used as a number | #10 |",
        "| `default = yes` (3 rows) | merge into a rare-category bucket or drop the level | #13 |",
        "| Full duplicates | remove before the train/test split | #11 |",
        "| Outliers in `campaign`, `age` | cap (winsorize) using thresholds fitted on train only | #12 |",
        "| `duration` | exclude from the main model (known only after the call) | #15 |",
        "",
    ]
    return "\n".join(lines)


def main(out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else PROJECT_ROOT / "reports"
    (out_dir / "findings").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    res = run_quality_checks(load_raw())
    (out_dir / "findings" / "data_quality.md").write_text(build_report(res), encoding="utf-8")
    res["summary"].to_csv(out_dir / "tables" / "data_quality.csv", index=False)

    print(f"Rows: {res['n_rows']}, duplicates: {res['duplicates']['full_duplicates']}, "
          f"pdays=999: {res['pdays']['pdays_999']}")
    print(f"Saved: {out_dir / 'findings' / 'data_quality.md'}")
    return res


if __name__ == "__main__":
    main()
