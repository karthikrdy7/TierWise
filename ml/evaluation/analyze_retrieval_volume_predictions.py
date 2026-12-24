
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    BASE_DIR
    / "ml/evaluation/retrieval_volume_test_predictions.csv"
)

OUTPUT_PATH = (
    BASE_DIR
    / "ml/evaluation/retrieval_volume_diagnostics.csv"
)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(PREDICTIONS_PATH)

required_columns = [
    "file_id",
    "actual_volume_gib_30d",
    "predicted_volume_gib_30d",
    "historical_baseline_gib",
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

actual = df["actual_volume_gib_30d"]
predicted = df["predicted_volume_gib_30d"]

df["error_gib"] = predicted - actual
df["absolute_error_gib"] = df["error_gib"].abs()


# --------------------------------------------------
# 3. OVERALL ERROR ANALYSIS
# --------------------------------------------------

print("\n===== OVERALL VOLUME DIAGNOSTICS =====")

print("Files:", len(df))
print(f"Actual volume: {actual.sum():.4f} GiB")
print(f"Predicted volume: {predicted.sum():.4f} GiB")

bias = (
    (predicted.sum() - actual.sum())
    / actual.sum()
    * 100
)

print(f"Forecast bias: {bias:.2f}%")

print(
    "MAE:",
    f"{df['absolute_error_gib'].mean():.4f} GiB"
)

print(
    "RMSE:",
    f"{np.sqrt((df['error_gib'] ** 2).mean()):.4f} GiB"
)

under = (df["error_gib"] < -0.01).sum()
over = (df["error_gib"] > 0.01).sum()
close = len(df) - under - over

print("\nUnderpredicted files:", under)
print("Overpredicted files:", over)
print("Within 0.01 GiB:", close)


# --------------------------------------------------
# 4. VOLUME GROUP ANALYSIS
# --------------------------------------------------

def volume_group(value):
    if value == 0:
        return "ZERO"
    elif value <= 0.1:
        return "LOW"
    elif value <= 1:
        return "MEDIUM"
    return "HIGH"


df["volume_group"] = actual.apply(volume_group)

print("\n===== PERFORMANCE BY ACTUAL VOLUME =====")

group_results = []

for group, subset in df.groupby("volume_group"):

    group_actual = subset["actual_volume_gib_30d"]
    group_predicted = subset["predicted_volume_gib_30d"]

    actual_total = group_actual.sum()
    predicted_total = group_predicted.sum()

    group_bias = (
        (predicted_total - actual_total)
        / actual_total * 100
        if actual_total > 0
        else np.nan
    )

    result = {
        "volume_group": group,
        "files": len(subset),
        "actual_gib": actual_total,
        "predicted_gib": predicted_total,
        "mae_gib": (
            group_predicted - group_actual
        ).abs().mean(),
        "bias_percent": group_bias,
    }

    group_results.append(result)

group_df = pd.DataFrame(group_results)

print(group_df.to_string(index=False))


# --------------------------------------------------
# 5. ZERO-VOLUME FILE ANALYSIS
# --------------------------------------------------

zero_df = df[df["actual_volume_gib_30d"] == 0]

print("\n===== ZERO ACTUAL VOLUME ANALYSIS =====")

print("Zero-volume files:", len(zero_df))

print(
    "Predicted volume for zero-volume files:",
    f"{zero_df['predicted_volume_gib_30d'].sum():.4f} GiB"
)

print(
    "Files with false positive volume:",
    (zero_df["predicted_volume_gib_30d"] > 0.01).sum()
)


# --------------------------------------------------
# 6. LARGEST ACTUAL RETRIEVALS
# --------------------------------------------------

print("\n===== TOP 15 ACTUAL VOLUME FILES =====")

top_files = df.nlargest(
    15,
    "actual_volume_gib_30d"
)[
    [
        "file_id",
        "actual_volume_gib_30d",
        "predicted_volume_gib_30d",
        "historical_baseline_gib",
        "error_gib",
    ]
]

print(top_files.to_string(index=False))


# --------------------------------------------------
# 7. SAVE DIAGNOSTICS
# --------------------------------------------------

group_df.to_csv(OUTPUT_PATH, index=False)

print("\nDiagnostics saved:", OUTPUT_PATH)

print("\nVOLUME DIAGNOSTICS COMPLETED")
