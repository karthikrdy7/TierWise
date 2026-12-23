
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data/processed/ml_dataset.csv"
MODEL_PATH = BASE_DIR / "ml/models/best_model.joblib"
OUTPUT_PATH = BASE_DIR / "ml/evaluation/threshold_analysis.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["file_id", "future_access_30d"])
y = df["future_access_30d"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load(MODEL_PATH)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("=" * 60)
print("       TIERWISE THRESHOLD OPTIMIZATION")
print("=" * 60)

# Generate out-of-fold probabilities using training data only.
oof_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

# Examine different classification thresholds.
thresholds = np.arange(0.20, 0.81, 0.05)

results = []

for threshold in thresholds:

    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_train, predictions, zero_division=0
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn)
    })

results_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_PATH, index=False)

print("\nOUT-OF-FOLD TRAINING RESULTS\n")
print(results_df.round(4).to_string(index=False))

print("\nSaved:", OUTPUT_PATH)

print("\n===== THRESHOLD ANALYSIS COMPLETED =====")
