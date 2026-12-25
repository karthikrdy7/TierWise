
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "ml/evaluation/two_stage_volume_test_predictions.csv"
)

df = pd.read_csv(DATA_PATH)

actual = df["actual_volume_gib_30d"]
predicted = df["two_stage_volume_gib"]

df["error"] = predicted - actual
df["absolute_error"] = df["error"].abs()

# Activity groups based on actual future volume.
conditions = [
    actual == 0,
    (actual > 0) & (actual <= 0.1),
    (actual > 0.1) & (actual <= 1),
    actual > 1
]

labels = ["ZERO", "LOW", "MEDIUM", "HIGH"]

df["activity_group"] = np.select(
    conditions,
    labels,
    default="UNKNOWN"
)

print("\n===== TWO-STAGE VOLUME DIAGNOSTICS =====")

print("\nOVERALL")
print("Files:", len(df))
print("Actual volume:", round(actual.sum(), 4), "GiB")
print("Predicted volume:", round(predicted.sum(), 4), "GiB")
print("MAE:", round(df["absolute_error"].mean(), 4))

print("\nPERFORMANCE BY ACTUAL VOLUME GROUP")

summary = df.groupby(
    "activity_group",
    observed=False
).agg(
    files=("file_id", "count"),
    actual_gib=("actual_volume_gib_30d", "sum"),
    predicted_gib=("two_stage_volume_gib", "sum"),
    mae=("absolute_error", "mean")
)

summary["bias_percent"] = np.where(
    summary["actual_gib"] > 0,
    (
        summary["predicted_gib"]
        - summary["actual_gib"]
    ) / summary["actual_gib"] * 100,
    np.nan
)

print(summary.round(4).to_string())

print("\nZERO-VOLUME FALSE POSITIVES")

zero = df[df["actual_volume_gib_30d"] == 0]

print("Zero-volume files:", len(zero))
print(
    "Predicted volume:",
    round(zero["two_stage_volume_gib"].sum(), 4),
    "GiB"
)

print(
    "Files predicted above 0.01 GiB:",
    int((zero["two_stage_volume_gib"] > 0.01).sum())
)

print("\nTOP 10 UNDERPREDICTED FILES")

under = df.sort_values(
    "error",
    ascending=True
).head(10)

print(
    under[
        [
            "file_id",
            "actual_volume_gib_30d",
            "access_probability",
            "conditional_volume_gib",
            "two_stage_volume_gib"
        ]
    ].round(4).to_string(index=False)
)

print("\nTWO-STAGE DIAGNOSTICS COMPLETED")
