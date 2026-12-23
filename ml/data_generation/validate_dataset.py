
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

FILES_PATH = BASE_DIR / "data/raw/files.csv"
EVENTS_PATH = BASE_DIR / "data/raw/access_events.csv"
FUTURE_PATH = BASE_DIR / "data/raw/future_events_validation.csv"
DATASET_PATH = BASE_DIR / "data/processed/ml_dataset.csv"


def inspect_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    print(f"\nFile: {path.name}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("Columns:", list(df.columns))

    return df


def main():
    print("=" * 55)
    print("          TIERWISE DATASET VALIDATION")
    print("=" * 55)

    files = inspect_file(FILES_PATH)
    events = inspect_file(EVENTS_PATH)
    future = inspect_file(FUTURE_PATH)
    dataset = inspect_file(DATASET_PATH)

    print("\n--- 1. DATA QUALITY ---")

    print("\nMissing values:")
    print(dataset.isnull().sum())

    print("\nDuplicate file IDs in ML dataset:")
    print(dataset["file_id"].duplicated().sum())

    print("\nDuplicate file IDs in files:")
    print(files["file_id"].duplicated().sum())

    print("\n--- 2. TARGET DISTRIBUTION ---")

    target_counts = dataset["future_access_30d"].value_counts()
    print(target_counts)

    print("\nTarget percentages:")
    print(
        dataset["future_access_30d"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n--- 3. FILE TYPE DISTRIBUTION ---")
    print(files["file_type"].value_counts())

    print("\n--- 4. FILE SIZE STATISTICS ---")
    print(files["file_size_mb"].describe().round(2))

    print("\n--- 5. ACCESS FREQUENCY ---")

    access_columns = [
        "accesses_last_7d",
        "accesses_last_30d",
        "accesses_last_90d",
        "accesses_last_180d",
    ]

    print(dataset[access_columns].describe().round(2))

    print("\n--- 6. EVENT DATA ---")
    print("Historical events:", len(events))
    print("Future validation events:", len(future))

    if len(events):
        print("Historical event types:")
        print(events["event_type"].value_counts())

    print("\n--- 7. DATASET CONSISTENCY ---")

    print(
        "Files vs ML dataset IDs:",
        files["file_id"].nunique(),
        dataset["file_id"].nunique()
    )

    print(
        "Historical events referencing unknown files:",
        (~events["file_id"].isin(files["file_id"])).sum()
    )

    print(
        "Future events referencing unknown files:",
        (~future["file_id"].isin(files["file_id"])).sum()
    )

    print("\n--- 8. FEATURE CHECK ---")

    print("Infinite values:", np.isinf(
        dataset.select_dtypes(include=np.number)
    ).sum().sum())

    print(
        "Negative access counts:",
        (dataset[access_columns] < 0).sum().sum()
    )

    print("\n--- VALIDATION COMPLETE ---")


if __name__ == "__main__":
    main()
