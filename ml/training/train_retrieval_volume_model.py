
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBRegressor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BASE_DIR / "data/processed/ml_dataset_with_policies.csv"
HISTORY_PATH = BASE_DIR / "data/raw/access_events.csv"
FUTURE_PATH = BASE_DIR / "data/raw/future_events_validation.csv"

MODEL_DIR = BASE_DIR / "ml/models"
EVALUATION_DIR = BASE_DIR / "ml/evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n===== TIERWISE RETRIEVAL VOLUME MODEL =====")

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
# 3. HISTORICAL FEATURES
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
# 4. CREATE FUTURE VOLUME TARGET
# --------------------------------------------------

future_volume = (
    future.groupby("file_id")["bytes_transferred"]
    .sum()
    .rename("future_bytes_30d")
)

dataset["future_bytes_30d"] = (
    dataset["file_id"]
    .map(future_volume)
    .fillna(0)
)

# Convert bytes to GiB
dataset["future_volume_gib_30d"] = (
    dataset["future_bytes_30d"] / (1024 ** 3)
)

dataset["historical_volume_gib_180d"] = (
    dataset["historical_bytes_transferred"] / (1024 ** 3)
)

print("\nFuture volume distribution (GiB):")
print(dataset["future_volume_gib_30d"].describe())


# --------------------------------------------------
# 5. DEFINE FEATURES AND TARGET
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

# Predict log1p(GiB) to handle skew and zero-volume files.
y = np.log1p(dataset["future_volume_gib_30d"])


# --------------------------------------------------
# 6. HISTORICAL VOLUME BASELINE
# --------------------------------------------------

# Historical period is 180 days.
# Scale observed historical volume to a 30-day estimate.
baseline_gib = (
    dataset["historical_volume_gib_180d"] / 6
)


# --------------------------------------------------
# 7. TRAIN / TEST SPLIT
# --------------------------------------------------
# --------------------------------------------------
# 7. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test, baseline_train, baseline_test = train_test_split(
    X,
    y,
    baseline_gib,
    test_size=0.20,
    random_state=42
)


actual_gib = np.expm1(y_test.to_numpy())

print("\nTraining files:", len(X_train))
print("Testing files:", len(X_test))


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
# 9. MODELS
# --------------------------------------------------

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="mae",
        random_state=42,
        n_jobs=4
    )
}


# --------------------------------------------------
# 10. EVALUATION
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    predicted = np.maximum(predicted, 0)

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


# --------------------------------------------------
# 11. TRAIN AND COMPARE
# --------------------------------------------------

trained_models = {}
predictions = {}

for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    # Convert log predictions back to GiB.
    predicted = np.expm1(pipeline.predict(X_test))
    predicted = np.maximum(predicted, 0)

    trained_models[name] = pipeline
    predictions[name] = predicted

    result = evaluate_model(
        name,
        actual_gib,
        predicted
    )

    results.append(result)

    print("MAE GiB:", round(result["MAE_GiB"], 4))
    print("RMSE GiB:", round(result["RMSE_GiB"], 4))
    print("R2:", round(result["R2"], 4))
    print(
        "Forecast bias:",
        round(result["forecast_bias_percent"], 2),
        "%"
    )


# --------------------------------------------------
# 12. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE_GiB"
)

results_df.to_csv(
    EVALUATION_DIR / "retrieval_volume_model_comparison.csv",
    index=False
)

print("\n===== VOLUME MODEL COMPARISON =====")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 13. SELECT BEST ML MODEL
# --------------------------------------------------

ml_results = results_df[
    results_df["model"] != "Historical Volume Baseline"
]

best_name = ml_results.iloc[0]["model"]

best_model = trained_models[best_name]

model_path = MODEL_DIR / "retrieval_volume_model.joblib"

joblib.dump(best_model, model_path)


# --------------------------------------------------
# 14. SAVE HOLDOUT PREDICTIONS
# --------------------------------------------------

best_predictions = predictions[best_name]

prediction_results = pd.DataFrame({
    "file_id": dataset.loc[X_test.index, "file_id"].values,
    "actual_volume_gib_30d": actual_gib,
    "predicted_volume_gib_30d": best_predictions,
    "historical_baseline_gib": baseline_test.to_numpy()
})

prediction_results.to_csv(
    EVALUATION_DIR / "retrieval_volume_test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 15. FINAL SUMMARY
# --------------------------------------------------

print("\n===== BEST RETRIEVAL VOLUME MODEL =====")
print("Selected model:", best_name)
print("Model saved:", model_path)

print("\nRETRIEVAL VOLUME MODEL TRAINING COMPLETED")
