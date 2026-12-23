
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

SOURCE_PATH = BASE_DIR / "data/processed/ml_dataset_with_policies.csv"
RESULT_PATH = BASE_DIR / "ml/optimization/results/storage_recommendations.csv"

source = pd.read_csv(SOURCE_PATH)[["file_id", "retrieval_policy"]]
results = pd.read_csv(RESULT_PATH)

# Check that both files contain the expected columns.
required_result_columns = {
    "file_id",
    "recommended_tier",
    "estimated_horizon_savings",
    "predicted_access_probability"
}

missing_columns = required_result_columns - set(results.columns)

if missing_columns:
    raise ValueError(f"Missing result columns: {missing_columns}")

# Avoid duplicate retrieval_policy column names.
df = results.merge(
    source.rename(
        columns={"retrieval_policy": "source_retrieval_policy"}
    ),
    on="file_id",
    how="inner",
    validate="one_to_one"
)

# Check that the optimizer preserved the original policy.
if "retrieval_policy" in df.columns:
    mismatch = (
        df["retrieval_policy"] != df["source_retrieval_policy"]
    )

    if mismatch.any():
        raise ValueError("Retrieval policy mismatch detected!")

    policy_col = "retrieval_policy"
else:
    policy_col = "source_retrieval_policy"

print("=" * 60)
print("       TIERWISE POLICY VALIDATION")
print("=" * 60)

print("\nFiles evaluated:", len(df))

print("\nPolicy distribution:")
print(df[policy_col].value_counts())

print("\nRecommendations by policy:")
print(pd.crosstab(df[policy_col], df["recommended_tier"]))

# INSTANT files must never be assigned to COLD.
instant_cold = df[
    (df[policy_col] == "INSTANT") &
    (df["recommended_tier"] == "COLD")
]

# Check missing recommendations.
missing = df["recommended_tier"].isna().sum()

# Check invalid probabilities.
invalid_probabilities = (
    (df["predicted_access_probability"] < 0) |
    (df["predicted_access_probability"] > 1)
).sum()

# Check negative savings.
negative_savings = (
    df["estimated_horizon_savings"] < -1e-6
).sum()

print("\nValidation checks:")
print("Missing recommendations:", missing)
print("INSTANT files assigned COLD:", len(instant_cold))
print("Invalid probabilities:", invalid_probabilities)
print("Negative savings:", negative_savings)

assert len(df) == len(source), "File count mismatch!"
assert missing == 0, "Missing recommendations found!"
assert len(instant_cold) == 0, "INSTANT policy violation!"
assert invalid_probabilities == 0, "Invalid probabilities!"
assert negative_savings == 0, "Negative savings found!"

print("\nPOLICY VALIDATION: PASSED")
