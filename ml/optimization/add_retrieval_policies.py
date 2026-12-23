
from pathlib import Path

import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data/processed/ml_dataset.csv"

OUTPUT_PATH = BASE_DIR / "data/processed/ml_dataset_with_policies.csv"

df = pd.read_csv(DATA_PATH)

rng = np.random.default_rng(42)

policies = ["INSTANT", "STANDARD", "ARCHIVE"]

# Synthetic policy assignment for initial testing.
# These are test assumptions, not real user preferences.
df["retrieval_policy"] = rng.choice(
    policies,
    size=len(df),
    p=[0.40, 0.35, 0.25]
)

df.to_csv(OUTPUT_PATH, index=False)

print("===== RETRIEVAL POLICY ASSIGNMENT =====")
print(df["retrieval_policy"].value_counts())
print("\nSaved:", OUTPUT_PATH)
