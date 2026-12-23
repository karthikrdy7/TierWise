
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

FORECAST_PATH = (
    BASE_DIR / "ml/optimization/results/retrieval_forecast.csv"
)

FUTURE_EVENTS_PATH = (
    BASE_DIR / "data/raw/future_events_validation.csv"
)

forecast = pd.read_csv(FORECAST_PATH)
future_events = pd.read_csv(FUTURE_EVENTS_PATH)

# Aggregate actual future events and transferred bytes.
actual = (
    future_events.groupby("file_id")
    .agg(
        actual_events=("event_type", "count"),
        actual_bytes=("bytes_transferred", "sum")
    )
    .reset_index()
)

# Include files with zero future events.
df = forecast.merge(
    actual,
    on="file_id",
    how="left",
    validate="one_to_one"
)

df[["actual_events", "actual_bytes"]] = (
    df[["actual_events", "actual_bytes"]].fillna(0)
)

# Forecasted versus actual retrieval counts.
y_true = df["actual_events"].to_numpy()
y_pred = df["expected_events_30d"].to_numpy()

# Forecasted versus actual transfer volume.
actual_gib = df["actual_bytes"] / (1024 ** 3)
predicted_gib = df["expected_retrieval_gib_30d"]

mae_events = np.mean(np.abs(y_true - y_pred))
rmse_events = np.sqrt(np.mean((y_true - y_pred) ** 2))

mae_gib = np.mean(np.abs(actual_gib - predicted_gib))

actual_total_events = y_true.sum()
predicted_total_events = y_pred.sum()

actual_total_gib = actual_gib.sum()
predicted_total_gib = predicted_gib.sum()

print("=" * 65)
print("       TIERWISE RETRIEVAL FORECAST VALIDATION")
print("=" * 65)

print("\nFILES")
print("Files evaluated:", len(df))
print("Files with actual future events:", (y_true > 0).sum())
print("Files without actual future events:", (y_true == 0).sum())

print("\nEVENT COUNT FORECAST")
print("Actual events:", int(actual_total_events))
print("Predicted events:", round(predicted_total_events, 2))
print("MAE:", round(mae_events, 4))
print("RMSE:", round(rmse_events, 4))

print("\nRETRIEVAL VOLUME FORECAST")
print("Actual volume (GiB):", round(actual_total_gib, 2))
print("Predicted volume (GiB):", round(predicted_total_gib, 2))
print("MAE (GiB per file):", round(mae_gib, 4))

print("\nAGGREGATE FORECAST BIAS")

if actual_total_events > 0:
    event_bias = (
        predicted_total_events - actual_total_events
    ) / actual_total_events * 100
    print("Event count bias:", round(event_bias, 2), "%")

if actual_total_gib > 0:
    volume_bias = (
        predicted_total_gib - actual_total_gib
    ) / actual_total_gib * 100
    print("Retrieval volume bias:", round(volume_bias, 2), "%")

# Save detailed comparison.
df["actual_retrieval_gib"] = actual_gib
df["event_count_error"] = y_pred - y_true
df["volume_error_gib"] = (
    predicted_gib - actual_gib
)

comparison_path = (
    BASE_DIR /
    "ml/optimization/results/retrieval_forecast_validation.csv"
)

df.to_csv(comparison_path, index=False)

print("\nSaved detailed comparison:", comparison_path)
print("\n===== VALIDATION COMPLETED =====")
