
from pathlib import Path
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

# Load pricing configuration
pricing_path = BASE_DIR / "config/aws_s3_pricing_ap_south_2.json"

with open(pricing_path) as f:
    pricing = json.load(f)

print("=" * 60)
print("TIERWISE OPTIMIZER V2 - INPUT AUDIT")
print("=" * 60)

print("\n1. AWS PRICING CONFIGURATION")
print("Region:", pricing.get("region"))
print("Planning horizon:", pricing.get("planning_horizon_days"))
print("Retention:", pricing.get("assumed_retention_days"))

for name, details in pricing["tiers"].items():
    print(f"\n{name}:")
    for key, value in details.items():
        print(f"  {key}: {value}")

# Load datasets
files = pd.read_csv(BASE_DIR / "data/raw/files.csv")
events = pd.read_csv(BASE_DIR / "data/raw/access_events.csv")
dataset = pd.read_csv(
    BASE_DIR / "data/processed/ml_dataset_with_policies.csv"
)

print("\n2. ACCESS EVENT DATA")
print("Rows:", len(events))
print("Columns:", events.columns.tolist())
print("\nEvent types:")
print(events["event_type"].value_counts())

print("\n3. FILE ACCESS FREQUENCY")
frequency = events.groupby("file_id").size()

print("Files with events:", frequency.size)
print("Mean events per active file:", round(frequency.mean(), 2))
print("Median events per active file:", frequency.median())
print("Maximum events for one file:", frequency.max())

print("\n4. BYTES TRANSFERRED")
print(events["bytes_transferred"].describe())

print("\n5. ML DATASET")
print("Rows:", len(dataset))
print("Columns:", dataset.columns.tolist())

print("\n6. SAMPLE ACCESS EVENTS")
print(events.head(5).to_string(index=False))

print("\n7. SAMPLE FILE FEATURES")
print(dataset.head(5).to_string(index=False))

print("\n===== INPUT AUDIT COMPLETED =====")
