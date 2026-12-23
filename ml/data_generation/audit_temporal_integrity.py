
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

files = pd.read_csv(BASE_DIR / "data/raw/files.csv")
events = pd.read_csv(BASE_DIR / "data/raw/access_events.csv")
future = pd.read_csv(BASE_DIR / "data/raw/future_events_validation.csv")
dataset = pd.read_csv(BASE_DIR / "data/processed/ml_dataset.csv")

PREDICTION_DATE = pd.Timestamp("2026-11-23")
END_DATE = pd.Timestamp("2026-12-23")

for df in (files, events, future):
    if "accessed_at" in df.columns:
        df["accessed_at"] = pd.to_datetime(df["accessed_at"])

events["accessed_at"] = pd.to_datetime(events["accessed_at"])
future["accessed_at"] = pd.to_datetime(future["accessed_at"])

print("=" * 55)
print("       TIERWISE TEMPORAL INTEGRITY AUDIT")
print("=" * 55)

# 1. Check historical and future boundaries
print("\n1. EVENT DATE BOUNDARIES")

historical_violations = (
    events["accessed_at"] >= PREDICTION_DATE
).sum()

future_violations = (
    (future["accessed_at"] < PREDICTION_DATE) |
    (future["accessed_at"] >= END_DATE)
).sum()

print("Historical events outside history:", historical_violations)
print("Future events outside validation window:", future_violations)

# 2. Recalculate historical access features
print("\n2. FEATURE RECOMPUTATION")

features = {
    "accesses_last_7d": 7,
    "accesses_last_30d": 30,
    "accesses_last_90d": 90,
    "accesses_last_180d": 180,
}

mismatches = {}

for column, days in features.items():
    start_date = PREDICTION_DATE - pd.Timedelta(days=days)

    actual = (
        events[
            (events["accessed_at"] >= start_date) &
            (events["accessed_at"] < PREDICTION_DATE)
        ]
        .groupby("file_id")
        .size()
    )

    expected = dataset["file_id"].map(actual).fillna(0).astype(int)
    stored = dataset[column].astype(int)

    mismatches[column] = int((expected != stored).sum())

    print(f"{column}: {mismatches[column]} mismatches")

# 3. Check target labels against future events
print("\n3. TARGET VERIFICATION")

future_access_ids = set(future["file_id"].unique())

expected_target = dataset["file_id"].isin(
    future_access_ids
).astype(int)

target_mismatches = (
    expected_target != dataset["future_access_30d"]
).sum()

print("Target mismatches:", target_mismatches)

# 4. Final result
print("\n4. FINAL RESULT")

passed = (
    historical_violations == 0
    and future_violations == 0
    and all(value == 0 for value in mismatches.values())
    and target_mismatches == 0
)

print("TEMPORAL AUDIT:", "PASS" if passed else "FAIL")
print("=" * 55)
