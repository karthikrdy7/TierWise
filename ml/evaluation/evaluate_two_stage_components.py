
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "ml/evaluation/two_stage_volume_test_predictions.csv"
)

df = pd.read_csv(DATA_PATH)

actual = df["actual_volume_gib_30d"].to_numpy()
probability = df["access_probability"].to_numpy()
conditional = df["conditional_volume_gib"].to_numpy()

actual_occurrence = (actual > 0).astype(int)

# --------------------------------------------------
# 1. OCCURRENCE CLASSIFIER
# --------------------------------------------------

print("\n===== STAGE 1: OCCURRENCE CLASSIFIER =====")

print("Actual positive files:", actual_occurrence.sum())
print("Actual zero-volume files:", (actual_occurrence == 0).sum())

print(
    "ROC-AUC:",
    round(roc_auc_score(actual_occurrence, probability), 4)
)

print(
    "PR-AUC:",
    round(average_precision_score(actual_occurrence, probability), 4)
)

print(
    "Brier score:",
    round(brier_score_loss(actual_occurrence, probability), 4)
)

for threshold in [0.25, 0.50, 0.75]:

    predicted_class = (
        probability >= threshold
    ).astype(int)

    print(f"\nThreshold: {threshold}")

    print(
        "Precision:",
        round(precision_score(
            actual_occurrence,
            predicted_class,
            zero_division=0
        ), 4)
    )

    print(
        "Recall:",
        round(recall_score(
            actual_occurrence,
            predicted_class,
            zero_division=0
        ), 4)
    )

    print(
        "F1:",
        round(f1_score(
            actual_occurrence,
            predicted_class,
            zero_division=0
        ), 4)
    )


# --------------------------------------------------
# 2. CONDITIONAL VOLUME REGRESSOR
# --------------------------------------------------

print("\n===== STAGE 2: CONDITIONAL VOLUME REGRESSOR =====")

positive_mask = actual > 0

positive_actual = actual[positive_mask]
positive_predicted = conditional[positive_mask]

print("Positive test files:", len(positive_actual))

print(
    "Actual positive volume:",
    round(positive_actual.sum(), 4),
    "GiB"
)

print(
    "Predicted conditional volume:",
    round(positive_predicted.sum(), 4),
    "GiB"
)

print(
    "MAE:",
    round(mean_absolute_error(
        positive_actual,
        positive_predicted
    ), 4)
)

print(
    "RMSE:",
    round(np.sqrt(mean_squared_error(
        positive_actual,
        positive_predicted
    )), 4)
)

print(
    "R2:",
    round(r2_score(
        positive_actual,
        positive_predicted
    ), 4)
)

bias = (
    (positive_predicted.sum() - positive_actual.sum())
    / positive_actual.sum()
) * 100

print("Conditional volume bias:", round(bias, 2), "%")


# --------------------------------------------------
# 3. HIGH-VOLUME CONDITIONAL PERFORMANCE
# --------------------------------------------------

print("\n===== HIGH-VOLUME FILES =====")

high_mask = positive_actual > 1

high_actual = positive_actual[high_mask]
high_predicted = positive_predicted[high_mask]

print("High-volume files:", len(high_actual))
print("Actual:", round(high_actual.sum(), 4), "GiB")
print("Predicted:", round(high_predicted.sum(), 4), "GiB")

high_bias = (
    (high_predicted.sum() - high_actual.sum())
    / high_actual.sum()
) * 100

print("High-volume conditional bias:", round(high_bias, 2), "%")

print("\nCOMPONENT EVALUATION COMPLETED")
