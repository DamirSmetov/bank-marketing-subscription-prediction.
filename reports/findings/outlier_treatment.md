# Outlier Treatment

Method: **quantile** capping. Thresholds are fitted on the train part only and then applied
to the test part. Rows are never removed: values beyond a threshold are replaced by the threshold.

For this report the data (after removing duplicates) is split chronologically: first 80% = train
(32940 rows), last 20% = test (8236 rows). The final split is defined in the ML part.

## Applied thresholds

| column | lower | upper | capped in train | capped in test |
|---|---|---|---|---|
| campaign | None | 16.0 | 304 | 0 |

## Decisions by column

| Column | Decision | Reason |
|---|---|---|
| `campaign` | cap at the 99th percentile of train | long right tail (max 56); only 1.6% of clients above the threshold subscribe, so extreme values add no information |
| `age` | **no capping** | all values (17–98) are valid; see the time shift below |
| `previous` | no capping | only 0–7, small integer counter |
| `pdays` | no capping | 999 is handled as a flag in #10 |
| `duration` | not used in the main model | leakage (#15) |
| macro indicators | no capping | one value per month, no errors |

## Why `age` is not capped

The 99th percentile of `age` on train is **60**.

| Part | Share of clients older than 60 | Subscription rate among them |
|---|---|---|
| train | 0.43% | 40.6% |
| test | 9.3% | 46.5% |

In the later period the bank calls many more older clients, and they subscribe often.
Capping `age` at the train threshold would merge all of them into one value and destroy this signal.
