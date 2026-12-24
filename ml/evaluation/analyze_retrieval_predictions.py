
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BASE_DIR / "data/processed/ml_dataset_with_policies.csv"
HISTORY_PATH = BASE_DIR / "data/raw/access_events.csv"
FUTURE_PATH = BASE_DIR / "data/raw/future_events_validation.csv"

MODEL_PATH = BASE_DIR / "ml/models/retrieval_count_model.joblib"

OUTPUT_DIR = BASE_DIR / "ml/evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

dataset = pd.read_csv(DATASET_PATH)
history = pd.read_csv(HISTORY_PATH)
future = pd.read_csv(FUTURE_PATH)

model = joblib.load(MODEL_PATH)

print("\n===== RETRIEVAL MODEL HOLDOUT VALIDATION =====")


# --------------------------------------------------
# 3. HISTORICAL FEATURES
# --------------------------------------------------

history["bytes_transferred"] = pd.to_numeric(
    history["bytes_transferred"],
    errors="coerce"
).fillna(0)

historical_features = history.groupby("file_id").agg(
    historical_event_count=("event_type", "count"),
    read_events=("event_type", lambda x: (x == "READ").sum()),
    download_events=("event_type", lambda x: (x == "DOWNLOAD").sum()),
    historical_bytes_transferred=("bytes_transferred", "sum")
).reset_index()

dataset = dataset.merge(
    historical_features,
    on="file_id",
    how="left"
)

historical_columns = [
    "historical_event_count",
    "read_events",
    "download_events",
    "historical_bytes_transferred"
]

dataset[historical_columns] = dataset[historical_columns].fillna(0)

dataset["avg_bytes_per_event"] = np.where(
    dataset["historical_event_count"] > 0,
    dataset["historical_bytes_transferred"]
    / dataset["historical_event_count"],
    0
)


# --------------------------------------------------
# 4. ACTUAL FUTURE TARGET
# --------------------------------------------------

future_counts = future.groupby("file_id").size()

dataset["actual_events_30d"] = (
    dataset["file_id"]
    .map(future_counts)
    .fillna(0)
)


# --------------------------------------------------
# 5. FEATURE SELECTION
# --------------------------------------------------

numeric_features = [
    "file_size_mb",
    "file_age_days",
    "days_since_last_access",
    "accesses_last_7d",
    "accesses_last_30d",
    "accesses_last_90d",
    "accesses_last_180d",
    "historical_event_count",
    "read_events",
    "download_events",
    "historical_bytes_transferred",
    "avg_bytes_per_event"
]

categorical_features = ["file_type"]

feature_columns = numeric_features + categorical_features

X = dataset[feature_columns]
y = dataset["actual_events_30d"]


# --------------------------------------------------
# 6. RECREATE ORIGINAL TEST SPLIT
# --------------------------------------------------

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

test_dataset = dataset.loc[X_test.index].copy()

actual = y_test.to_numpy()

predicted = np.maximum(
    model.predict(X_test),
    0
)

test_dataset["actual_events_30d"] = actual
test_dataset["predicted_events_30d"] = predicted

print("\nFiles evaluated:", len(test_dataset))


# --------------------------------------------------
# 7. OVERALL PERFORMANCE
# --------------------------------------------------

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

r2 = r2_score(actual, predicted)

actual_total = actual.sum()
predicted_total = predicted.sum()

bias = (
    (predicted_total - actual_total)
    / actual_total * 100
    if actual_total > 0 else 0
)

print("\nOVERALL PERFORMANCE")
print("------------------------------")
print("Actual events:", actual_total)
print("Predicted events:", round(predicted_total, 2))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))
print("Forecast bias:", round(bias, 2), "%")


# --------------------------------------------------
# 8. PERFORMANCE BY ACTIVITY GROUP
# --------------------------------------------------

test_dataset["activity_group"] = pd.cut(
    test_dataset["actual_events_30d"],
    bins=[-1, 0, 3, 10, float("inf")],
    labels=["INACTIVE", "LOW", "MEDIUM", "HIGH"]
)

activity_results = []

for group, df in test_dataset.groupby(
    "activity_group",
    observed=True
):

    group_actual = df["actual_events_30d"]
    group_predicted = df["predicted_events_30d"]

    group_bias = (
        (group_predicted.sum() - group_actual.sum())
        / group_actual.sum() * 100
        if group_actual.sum() > 0 else 0
    )

    activity_results.append({
        "activity_group": group,
        "files": len(df),
        "actual_events": group_actual.sum(),
        "predicted_events": round(group_predicted.sum(), 2),
        "MAE": round(
            mean_absolute_error(
                group_actual,
                group_predicted
            ), 4
        ),
        "bias_percent": round(group_bias, 2)
    })

activity_df = pd.DataFrame(activity_results)

print("\nPERFORMANCE BY ACTUAL ACTIVITY")
print("------------------------------")
print(activity_df.to_string(index=False))


# --------------------------------------------------
# 9. PREDICTION ERROR ANALYSIS
# --------------------------------------------------

test_dataset["prediction_error"] = (
    test_dataset["predicted_events_30d"]
    - test_dataset["actual_events_30d"]
)

underpredicted = (
    test_dataset["prediction_error"] < -0.5
).sum()

overpredicted = (
    test_dataset["prediction_error"] > 0.5
).sum()

approximately_correct = (
    test_dataset["prediction_error"].abs() <= 0.5
).sum()

print("\nPREDICTION ERROR DISTRIBUTION")
print("------------------------------")
print("Underpredicted files:", underpredicted)
print("Overpredicted files:", overpredicted)
print("Approximately correct:", approximately_correct)


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

activity_df.to_csv(
    OUTPUT_DIR / "retrieval_activity_analysis.csv",
    index=False
)

test_dataset[
    [
        "file_id",
        "actual_events_30d",
        "predicted_events_30d",
        "prediction_error",
        "activity_group"
    ]
].to_csv(
    OUTPUT_DIR / "retrieval_prediction_analysis.csv",
    index=False
)

print("\nSaved:")
print("retrieval_activity_analysis.csv")
print("retrieval_prediction_analysis.csv")

print("\nHOLDOUT VALIDATION COMPLETED")
