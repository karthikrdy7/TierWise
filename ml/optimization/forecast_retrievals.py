
from pathlib import Path

import joblib
import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data/processed/ml_dataset_with_policies.csv"
EVENTS_PATH = BASE_DIR / "data/raw/access_events.csv"
MODEL_PATH = BASE_DIR / "ml/models/best_model.joblib"

OUTPUT_DIR = BASE_DIR / "ml/optimization/results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "retrieval_forecast.csv"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

files = pd.read_csv(DATA_PATH)
events = pd.read_csv(EVENTS_PATH)

model = joblib.load(MODEL_PATH)

TARGET = "future_access_30d"

X = files.drop(columns=["file_id", TARGET, "retrieval_policy"])

files["predicted_access_probability"] = (
    model.predict_proba(X)[:, 1]
)


# --------------------------------------------------
# 3. HISTORICAL EVENT AGGREGATION
# --------------------------------------------------

event_stats = (
    events.groupby("file_id")
    .agg(
        historical_event_count=("event_type", "count"),
        historical_bytes_transferred=("bytes_transferred", "sum"),
        read_events=(
            "event_type",
            lambda x: (x == "READ").sum()
        ),
        download_events=(
            "event_type",
            lambda x: (x == "DOWNLOAD").sum()
        )
    )
    .reset_index()
)

files = files.merge(
    event_stats,
    on="file_id",
    how="left",
    validate="one_to_one"
)

numeric_columns = [
    "historical_event_count",
    "historical_bytes_transferred",
    "read_events",
    "download_events"
]

files[numeric_columns] = (
    files[numeric_columns].fillna(0)
)


# --------------------------------------------------
# 4. ESTIMATE 90-DAY EVENT COUNT
# --------------------------------------------------

# Historical event frequency estimates
files["historical_events_per_30d"] = (
    files["historical_event_count"] / 6
)

files["historical_events_per_90d"] = (
    files["historical_event_count"] / 2
)

# 30-day forecast: matches the ML prediction horizon
files["expected_events_30d"] = (
    files["predicted_access_probability"]
    * files["historical_events_per_30d"].clip(lower=1)
)

# 90-day planning estimate
files["expected_events_90d"] = (
    files["predicted_access_probability"]
    * files["historical_events_per_90d"].clip(lower=1)
)


# --------------------------------------------------
# 5. ESTIMATE BYTES PER EVENT
# --------------------------------------------------

files["average_bytes_per_event"] = np.where(
    files["historical_event_count"] > 0,

    files["historical_bytes_transferred"]
    / files["historical_event_count"],

    0
)


# --------------------------------------------------
# 6. ESTIMATE RETRIEVAL VOLUME
# --------------------------------------------------

files["expected_retrieval_bytes_30d"] = (
    files["expected_events_30d"]
    * files["average_bytes_per_event"]
)

files["expected_retrieval_gib_30d"] = (
    files["expected_retrieval_bytes_30d"] / (1024 ** 3)
)

files["expected_retrieval_bytes_90d"] = (
    files["expected_events_90d"]
    * files["average_bytes_per_event"]
)

files["expected_retrieval_gib_90d"] = (
    files["expected_retrieval_bytes_90d"] / (1024 ** 3)
)

# --------------------------------------------------
# 7. SAVE FORECAST
# --------------------------------------------------

output_columns = [
    "file_id",
    "file_type",
    "file_size_mb",
    "retrieval_policy",
    "predicted_access_probability",

    "historical_event_count",
    "read_events",
    "download_events",
    "historical_bytes_transferred",
    "average_bytes_per_event",

    "expected_events_30d",
    "expected_retrieval_bytes_30d",
    "expected_retrieval_gib_30d",

    "expected_events_90d",
    "expected_retrieval_bytes_90d",
    "expected_retrieval_gib_90d"
]

forecast = files[output_columns].copy()

forecast.to_csv(OUTPUT_PATH, index=False)


# --------------------------------------------------
# 8. SUMMARY
# --------------------------------------------------

print("=" * 65)
print("       TIERWISE RETRIEVAL FORECAST")
print("=" * 65)

print("\nFiles forecast:", len(forecast))

print(
    "\nExpected retrieval events over 90 days:",
    round(forecast["expected_events_90d"].sum(), 2)
)

print(
    "\nExpected retrieval volume (GiB):",
    round(forecast["expected_retrieval_gib_90d"].sum(), 2)
)

print(
    "\nFiles with historical events:",
    (forecast["historical_event_count"] > 0).sum()
)

print(
    "\nFiles without historical events:",
    (forecast["historical_event_count"] == 0).sum()
)

print("\nAverage predicted access probability:")
print(
    round(
        forecast["predicted_access_probability"].mean(),
        4
    )
)

print("\nSample forecasts:")

print(
    forecast[
        [
            "file_id",
            "predicted_access_probability",
            "historical_event_count",
            "expected_events_30d",
            "expected_events_90d",
            "expected_retrieval_gib_30d",
            "expected_retrieval_gib_90d"
        ]
    ].head(10).to_string(index=False)
)
print("\nSaved:", OUTPUT_PATH)
print("\n===== RETRIEVAL FORECAST COMPLETED =====")
