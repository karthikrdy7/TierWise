
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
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

print("\n===== TIERWISE RETRIEVAL COUNT MODEL =====")

dataset = pd.read_csv(DATASET_PATH)
history = pd.read_csv(HISTORY_PATH)
future = pd.read_csv(FUTURE_PATH)

print("\nLoaded:")
print("Files:", len(dataset))
print("Historical events:", len(history))
print("Future events:", len(future))


# --------------------------------------------------
# 3. CREATE HISTORICAL FEATURES
# --------------------------------------------------

history["bytes_transferred"] = pd.to_numeric(
    history["bytes_transferred"], errors="coerce"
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

dataset[historical_columns] = (
    dataset[historical_columns].fillna(0)
)

dataset["avg_bytes_per_event"] = np.where(
    dataset["historical_event_count"] > 0,
    dataset["historical_bytes_transferred"]
    / dataset["historical_event_count"],
    0
)


# --------------------------------------------------
# 4. CREATE FUTURE TARGET
# --------------------------------------------------

future_counts = (
    future.groupby("file_id")
    .size()
    .rename("future_event_count_30d")
)

dataset["future_event_count_30d"] = (
    dataset["file_id"]
    .map(future_counts)
    .fillna(0)
)

dataset["future_event_count_30d"] = (
    dataset["future_event_count_30d"].astype(int)
)

print("\nFuture event distribution:")
print(dataset["future_event_count_30d"].describe())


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
y = dataset["future_event_count_30d"].copy()

# Historical-frequency baseline:
# 180 days of historical events converted to a 30-day rate.
baseline = dataset["historical_event_count"] / 6


# --------------------------------------------------
# 6. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test, baseline_train, baseline_test = (
    train_test_split(
        X,
        y,
        baseline,
        test_size=0.20,
        random_state=42
    )
)

print("\nTraining files:", len(X_train))
print("Testing files:", len(X_test))


# --------------------------------------------------
# 7. PREPROCESSING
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
# 8. DEFINE MODELS
# --------------------------------------------------

models = {
    "Poisson Regression": PoissonRegressor(
        alpha=0.1,
        max_iter=2000
    ),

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
        objective="count:poisson",
        eval_metric="mae",
        random_state=42,
        n_jobs=4
    )
}


# --------------------------------------------------
# 9. EVALUATION FUNCTION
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
        (predicted_total - actual_total) / actual_total * 100
        if actual_total > 0 else 0
    )

    return {
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "actual_events": actual_total,
        "predicted_events": predicted_total,
        "forecast_bias_percent": bias
    }


# --------------------------------------------------
# 10. EVALUATE BASELINE
# --------------------------------------------------

results = []

baseline_result = evaluate_model(
    "Historical Frequency Baseline",
    y_test,
    baseline_test.to_numpy()
)

results.append(baseline_result)


# --------------------------------------------------
# 11. TRAIN AND EVALUATE MODELS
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

    predicted = pipeline.predict(X_test)
    predicted = np.maximum(predicted, 0)

    trained_models[name] = pipeline
    predictions[name] = predicted

    result = evaluate_model(
        name,
        y_test,
        predicted
    )

    results.append(result)

    print("MAE:", round(result["MAE"], 4))
    print("RMSE:", round(result["RMSE"], 4))
    print("R2:", round(result["R2"], 4))
    print(
        "Forecast bias:",
        round(result["forecast_bias_percent"], 2),
        "%"
    )


# --------------------------------------------------
# 12. COMPARE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["MAE", "forecast_bias_percent"],
    key=lambda col: col.abs()
    if col.name == "forecast_bias_percent"
    else col
)

results_path = (
    EVALUATION_DIR / "retrieval_model_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 13. SELECT BEST MODEL
# --------------------------------------------------

# Select by lowest MAE among trained ML models.
# Baseline is retained for comparison, not deployment.

ml_results = results_df[
    results_df["model"] != "Historical Frequency Baseline"
]

best_name = ml_results.iloc[0]["model"]
best_model = trained_models[best_name]

model_path = MODEL_DIR / "retrieval_count_model.joblib"

joblib.dump(best_model, model_path)


# --------------------------------------------------
# 14. SAVE TEST PREDICTIONS
# --------------------------------------------------

best_predictions = predictions[best_name]

prediction_results = pd.DataFrame({
    "file_id": dataset.loc[X_test.index, "file_id"].values,
    "actual_event_count_30d": y_test.values,
    "predicted_event_count_30d": best_predictions,
    "historical_baseline_30d": baseline_test.values
})

prediction_results.to_csv(
    EVALUATION_DIR / "retrieval_count_test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 15. FINAL SUMMARY
# --------------------------------------------------

print("\n===== BEST RETRIEVAL MODEL =====")
print("Selected model:", best_name)
print("Model saved:", model_path)
print("Comparison saved:", results_path)

print("\nRETRIEVAL COUNT MODEL TRAINING COMPLETED")
