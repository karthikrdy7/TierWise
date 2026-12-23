
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

# ==========================================
# TIERWISE SYNTHETIC DATASET GENERATOR
# ==========================================

RANDOM_SEED = 42
NUM_FILES = 1000

HISTORY_DAYS = 180
FUTURE_DAYS = 30
TOTAL_DAYS = HISTORY_DAYS + FUTURE_DAYS

rng = np.random.default_rng(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Fixed simulation date for reproducibility
END_DATE = pd.Timestamp("2026-12-23 00:00:00")
START_DATE = END_DATE - pd.Timedelta(days=TOTAL_DAYS)

PREDICTION_DATE = START_DATE + pd.Timedelta(days=HISTORY_DAYS)

FILE_TYPES = ["PDF", "DOCX", "CSV", "JPG", "MP4", "ZIP"]

FILE_TYPE_WEIGHTS = [0.25, 0.20, 0.15, 0.15, 0.15, 0.10]

BEHAVIOURS = ["FREQUENT", "OCCASIONAL", "RARE", "INACTIVE"]

BEHAVIOUR_WEIGHTS = [0.20, 0.35, 0.30, 0.15]

# Expected daily probability of an access opportunity
DAILY_ACCESS_RATES = {
    "FREQUENT": 0.65,
    "OCCASIONAL": 0.12,
    "RARE": 0.025,
    "INACTIVE": 0.002
}

# ==========================================
# 1. GENERATE FILE METADATA
# ==========================================

print("Generating file metadata...")

files = []

for i in range(NUM_FILES):

    file_id = f"FILE{i + 1:05d}"

    file_type = rng.choice(
        FILE_TYPES,
        p=FILE_TYPE_WEIGHTS
    )

    behaviour = rng.choice(
        BEHAVIOURS,
        p=BEHAVIOUR_WEIGHTS
    )

    # File sizes in MB, with different distributions
    size_ranges = {
        "PDF": (0.1, 100),
        "DOCX": (0.1, 50),
        "CSV": (1, 500),
        "JPG": (0.1, 25),
        "MP4": (50, 5000),
        "ZIP": (10, 2000)
    }

    min_size, max_size = size_ranges[file_type]

    file_size_mb = round(
        float(rng.uniform(min_size, max_size)),
        2
    )

    upload_offset = int(
        rng.integers(0, HISTORY_DAYS + 1)
    )

    uploaded_at = START_DATE + pd.Timedelta(
        days=upload_offset
    )

    files.append({
        "file_id": file_id,
        "file_name": f"{file_id}.{file_type.lower()}",
        "file_type": file_type,
        "file_size_mb": file_size_mb,
        "uploaded_at": uploaded_at,
        "behaviour": behaviour
    })

files_df = pd.DataFrame(files)

# ==========================================
# 2. GENERATE ACCESS EVENTS
# ==========================================

print("Generating access events...")

events = []

for file in files:

    file_id = file["file_id"]
    behaviour = file["behaviour"]
    uploaded_at = file["uploaded_at"]

    daily_rate = DAILY_ACCESS_RATES[behaviour]

    # Generate access opportunities for each day
    for day in range(TOTAL_DAYS):

        event_date = START_DATE + pd.Timedelta(days=day)

        if event_date < uploaded_at:
            continue

        # Do not allow access before file upload
        if rng.random() >= daily_rate:
            continue

        # Weekly pattern: lower activity on weekends
        weekday_factor = (
            0.65 if event_date.dayofweek >= 5 else 1.0
        )

        # Occasional temporary access spikes
        spike_factor = (
            3.0 if rng.random() < 0.025 else 1.0
        )

        if rng.random() >= min(
            1.0,
            weekday_factor * spike_factor
        ):
            continue

        # One or two operations per access opportunity
        number_of_events = (
            2 if rng.random() < 0.15 else 1
        )

        for _ in range(number_of_events):

            event_time = event_date + pd.Timedelta(
                seconds=int(rng.integers(0, 86400))
            )

            event_type = rng.choice(
                ["READ", "DOWNLOAD"],
                p=[0.75, 0.25]
            )

            bytes_transferred = int(
                file["file_size_mb"] * 1024 * 1024
                * rng.uniform(0.1, 1.0)
            )

            events.append({
                "file_id": file_id,
                "event_type": event_type,
                "accessed_at": event_time,
                "bytes_transferred": bytes_transferred
            })

events_df = pd.DataFrame(events)

if events_df.empty:
    events_df = pd.DataFrame(
        columns=[
            "file_id",
            "event_type",
            "accessed_at",
            "bytes_transferred"
        ]
    )

events_df = events_df.sort_values(
    "accessed_at"
).reset_index(drop=True)

# ==========================================
# 3. SPLIT HISTORICAL AND FUTURE EVENTS
# ==========================================

historical_events = events_df[
    events_df["accessed_at"] < PREDICTION_DATE
].copy()

future_events = events_df[
    events_df["accessed_at"] >= PREDICTION_DATE
].copy()

# ==========================================
# 4. GENERATE ML FEATURES
# ==========================================

print("Generating historical features...")

features = []

for file in files:

    file_id = file["file_id"]

    history = historical_events[
        historical_events["file_id"] == file_id
    ]

    future = future_events[
        future_events["file_id"] == file_id
    ]

    if history.empty:
        days_since_last_access = HISTORY_DAYS
    else:
        last_access = history["accessed_at"].max()

        days_since_last_access = (
            PREDICTION_DATE - last_access
        ).total_seconds() / 86400

    accesses_7d = (
        history["accessed_at"] >=
        PREDICTION_DATE - pd.Timedelta(days=7)
    ).sum()

    accesses_30d = (
        history["accessed_at"] >=
        PREDICTION_DATE - pd.Timedelta(days=30)
    ).sum()

    accesses_90d = (
        history["accessed_at"] >=
        PREDICTION_DATE - pd.Timedelta(days=90)
    ).sum()

    accesses_180d = len(history)

    # Target: at least one future event in the next 30 days
    future_access = int(not future.empty)

    features.append({
        "file_id": file_id,
        "file_type": file["file_type"],
        "file_size_mb": file["file_size_mb"],
        "file_age_days": (
            PREDICTION_DATE - file["uploaded_at"]
        ).total_seconds() / 86400,
        "days_since_last_access": days_since_last_access,
        "accesses_last_7d": int(accesses_7d),
        "accesses_last_30d": int(accesses_30d),
        "accesses_last_90d": int(accesses_90d),
        "accesses_last_180d": int(accesses_180d),
        "future_access_30d": future_access
    })

ml_df = pd.DataFrame(features)

# ==========================================
# 5. SAVE DATASETS
# ==========================================

files_df.drop(
    columns=["behaviour"]
).to_csv(RAW_DIR / "files.csv", index=False)

historical_events.to_csv(
    RAW_DIR / "access_events.csv",
    index=False
)

future_events.to_csv(
    RAW_DIR / "future_events_validation.csv",
    index=False
)

ml_df.to_csv(
    BASE_DIR / "data" / "processed" / "ml_dataset.csv",
    index=False
)

# ==========================================
# 6. SUMMARY
# ==========================================

print("\n===== TIERWISE DATASET SUMMARY =====")

print("Total files:", len(files_df))
print("Historical events:", len(historical_events))
print("Future events:", len(future_events))

print("\nBehaviour distribution:")
print(files_df["behaviour"].value_counts())

print("\nFuture access distribution:")
print(ml_df["future_access_30d"].value_counts())

print("\nML dataset shape:", ml_df.shape)

print("\nSaved files:")
print("data/raw/files.csv")
print("data/raw/access_events.csv")
print("data/raw/future_events_validation.csv")
print("data/processed/ml_dataset.csv")

print("\nDataset generation completed.")
