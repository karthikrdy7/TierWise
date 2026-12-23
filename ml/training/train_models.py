
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data/processed/ml_dataset.csv"
MODEL_DIR = BASE_DIR / "ml/models"
RESULT_DIR = BASE_DIR / "ml/evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("=" * 65)
print("             TIERWISE ML MODEL TRAINING")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)

TARGET = "future_access_30d"

# file_id is an identifier, not a predictive feature.
X = df.drop(columns=["file_id", TARGET])
y = df[TARGET].astype(int)

NUMERIC_FEATURES = [
    "file_size_mb",
    "file_age_days",
    "days_since_last_access",
    "accesses_last_7d",
    "accesses_last_30d",
    "accesses_last_90d",
    "accesses_last_180d"
]

CATEGORICAL_FEATURES = ["file_type"]

print("\nFeatures:", list(X.columns))
print("\nTarget distribution:")
print(y.value_counts())


# --------------------------------------------------
# 3. TRAIN / TEST SPLIT
# --------------------------------------------------

# Stratification preserves the target class proportions.
# This is a file-level holdout, not a true temporal backtest.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

def create_preprocessor(scale_numeric=False):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", create_preprocessor(scale_numeric=True)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=4
        ))
    ])
}


# --------------------------------------------------
# 6. CROSS-VALIDATION ON TRAINING DATA
# --------------------------------------------------

print("\n" + "=" * 65)
print("             CROSS-VALIDATION")
print("=" * 65)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = {}

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    cv_results[name] = {
        "mean_roc_auc": float(scores.mean()),
        "std_roc_auc": float(scores.std())
    }

    print(
        f"\n{name}: "
        f"{scores.mean():.4f} "
        f"(+/- {scores.std():.4f})"
    )


# --------------------------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------------------------

print("\n" + "=" * 65)
print("             HOLDOUT TEST RESULTS")
print("=" * 65)

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_probability),
        "pr_auc": average_precision_score(y_test, y_probability)
    }

    results.append(metrics)
    trained_models[name] = model

    safe_name = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        MODEL_DIR / f"{safe_name}.joblib"
    )

    matrix = confusion_matrix(y_test, y_pred)

    pd.DataFrame(
        matrix,
        index=["Actual_NO", "Actual_YES"],
        columns=["Predicted_NO", "Predicted_YES"]
    ).to_csv(
        RESULT_DIR / f"{safe_name}_confusion_matrix.csv"
    )

    print("\nMetrics:")
    for metric, value in metrics.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


# --------------------------------------------------
# 8. SAVE COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False
)

results_df.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

with open(RESULT_DIR / "cross_validation_results.json", "w") as f:
    json.dump(cv_results, f, indent=4)


# --------------------------------------------------
# 9. SELECT MODEL USING TRAINING CV
# --------------------------------------------------

best_model_name = max(
    cv_results,
    key=lambda name: cv_results[name]["mean_roc_auc"]
)

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)

with open(RESULT_DIR / "best_model.json", "w") as f:
    json.dump({
        "model": best_model_name,
        "selection_metric": "5-fold training ROC-AUC",
        "cross_validation_roc_auc": cv_results[best_model_name]
    }, f, indent=4)


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("             MODEL COMPARISON")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

print("\nBest model selected using training CV:", best_model_name)

print("\nSaved models:")
for path in sorted(MODEL_DIR.glob("*.joblib")):
    print(path.name)

print("\nSaved evaluation files:")
for path in sorted(RESULT_DIR.iterdir()):
    print(path.name)

print("\n===== TIERWISE TRAINING COMPLETED =====")
