
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BASE_DIR / "data/processed/ml_dataset_with_policies.csv"
HISTORY_PATH = BASE_DIR / "data/raw/access_events.csv"
FUTURE_PATH = BASE_DIR / "data/raw/future_events_validation.csv"

ACCESS_MODEL_PATH = BASE_DIR / "ml/models/best_model.joblib"
SINGLE_STAGE_PATH = BASE_DIR / "ml/models/retrieval_volume_model.joblib"

MODEL_DIR = BASE_DIR / "ml/models"
EVALUATION_DIR = BASE_DIR / "ml/evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n===== TIERWISE TWO-STAGE VOLUME MODEL =====")

dataset = pd.read_csv(DATASET_PATH)
history = pd.read_csv(HISTORY_PATH)
future = pd.read_csv(FUTURE_PATH)

history["bytes_transferred"] = pd.to_numeric(
    history["bytes_transferred"], errors="coerce"
).fillna(0)

future["bytes_transferred"] = pd.to_numeric(
    future["bytes_transferred"], errors="coerce"
).fillna(0)

print("Files:", len(dataset))
print("Historical events:", len(history))
print("Future events:", len(future))


# --------------------------------------------------
# 3. BUILD HISTORICAL FEATURES
# --------------------------------------------------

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
# 4. BUILD FUTURE VOLUME TARGET
# --------------------------------------------------

future_volume = (
    future.groupby("file_id")["bytes_transferred"]
    .sum()
)

dataset["future_bytes_30d"] = (
    dataset["file_id"]
    .map(future_volume)
    .fillna(0)
)

dataset["future_volume_gib_30d"] = (
    dataset["future_bytes_30d"] / (1024 ** 3)
)

dataset["historical_volume_gib_180d"] = (
    dataset["historical_bytes_transferred"] / (1024 ** 3)
)

# Binary target: at least one future transfer with positive volume.
dataset["future_retrieval_30d"] = (
    dataset["future_volume_gib_30d"] > 0
).astype(int)

print("\nPositive-volume files:",
      int(dataset["future_retrieval_30d"].sum()))

print("Zero-volume files:",
      int((dataset["future_retrieval_30d"] == 0).sum()))


# --------------------------------------------------
# 5. FEATURES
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

X = dataset[feature_columns].copy()

y_volume = dataset["future_volume_gib_30d"].copy()
y_occurrence = dataset["future_retrieval_30d"].copy()

baseline_gib = (
    dataset["historical_volume_gib_180d"] / 6
)


# --------------------------------------------------
# 6. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test, occurrence_train, occurrence_test, baseline_train, baseline_test = train_test_split(
    X,
    y_volume,
    y_occurrence,
    baseline_gib,
    test_size=0.20,
    random_state=42
)

actual_gib = y_test.to_numpy()

print("\nTraining files:", len(X_train))
print("Testing files:", len(X_test))

print(
    "Positive training files:",
    int(occurrence_train.sum())
)

print(
    "Positive testing files:",
    int(occurrence_test.sum())
)


# --------------------------------------------------
# 7. LOAD EXISTING ACCESS MODEL
# --------------------------------------------------

# --------------------------------------------------
# TRAIN OCCURRENCE CLASSIFIER — STAGE 1
# --------------------------------------------------

occurrence_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train ONLY on the training files.
occurrence_model.fit(
    X_train,
    occurrence_train.astype(int)
)

# Predict probabilities on unseen test files.
access_probabilities = occurrence_model.predict_proba(X_test)[:, 1]

# Save the independently trained occurrence classifier.
joblib.dump(
    occurrence_model,
    MODEL_DIR / "two_stage_occurrence_model.joblib"
)

print("\nOccurrence classifier trained.")
print("Access probabilities generated.")
# --------------------------------------------------
# 8. PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# --------------------------------------------------
# 9. TRAIN CONDITIONAL VOLUME MODEL
# --------------------------------------------------

# Only positive-volume training files are used.
positive_train = y_train > 0

X_positive_train = X_train.loc[positive_train]

y_positive_train = np.log1p(
    y_train.loc[positive_train]
)

print("\nConditional training files:", len(X_positive_train))

conditional_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="mae",
        random_state=42,
        n_jobs=4
    ))
])

print("\nTraining conditional volume regressor...")

conditional_model.fit(
    X_positive_train,
    y_positive_train
)


# --------------------------------------------------
# 10. TWO-STAGE PREDICTION
# --------------------------------------------------

conditional_prediction = np.expm1(
    conditional_model.predict(X_test)
)

conditional_prediction = np.maximum(
    conditional_prediction,
    0
)

# Expected volume = occurrence probability * conditional volume.
two_stage_prediction = (
    access_probabilities * conditional_prediction
)

two_stage_prediction = np.maximum(
    two_stage_prediction,
    0
)


# --------------------------------------------------
# 11. EVALUATION
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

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

    return {
        "model": name,
        "MAE_GiB": mae,
        "RMSE_GiB": rmse,
        "R2": r2,
        "actual_GiB": actual_total,
        "predicted_GiB": predicted_total,
        "forecast_bias_percent": bias
    }


results = []

results.append(
    evaluate_model(
        "Historical Volume Baseline",
        actual_gib,
        baseline_test.to_numpy()
    )
)

results.append(
    evaluate_model(
        "Two-Stage Model",
        actual_gib,
        two_stage_prediction
    )
)


# --------------------------------------------------
# 12. COMPARE WITH EXISTING SINGLE-STAGE MODEL
# --------------------------------------------------

if SINGLE_STAGE_PATH.exists():

    single_stage_model = joblib.load(SINGLE_STAGE_PATH)

    single_stage_prediction = np.expm1(
        single_stage_model.predict(X_test)
    )

    single_stage_prediction = np.maximum(
        single_stage_prediction,
        0
    )

    results.append(
        evaluate_model(
            "Single-Stage XGBoost/RF",
            actual_gib,
            single_stage_prediction
        )
    )


# --------------------------------------------------
# 13. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE_GiB"
)

results_df.to_csv(
    EVALUATION_DIR / "two_stage_volume_comparison.csv",
    index=False
)

print("\n===== TWO-STAGE MODEL COMPARISON =====")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 14. SAVE HOLDOUT PREDICTIONS
# --------------------------------------------------

prediction_results = pd.DataFrame({
    "file_id": dataset.loc[X_test.index, "file_id"].values,
    "actual_volume_gib_30d": actual_gib,
    "access_probability": access_probabilities,
    "conditional_volume_gib": conditional_prediction,
    "two_stage_volume_gib": two_stage_prediction,
    "historical_baseline_gib": baseline_test.to_numpy()
})

prediction_results.to_csv(
    EVALUATION_DIR / "two_stage_volume_test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 15. SAVE CONDITIONAL MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "conditional_volume_model.joblib"

joblib.dump(
    conditional_model,
    model_path
)

print("\nConditional model saved:", model_path)

print("\nTWO-STAGE VOLUME MODEL TRAINING COMPLETED")
