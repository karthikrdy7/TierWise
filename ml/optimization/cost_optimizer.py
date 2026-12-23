
from pathlib import Path
import json

import joblib
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data/processed/ml_dataset.csv"

MODEL_PATH = BASE_DIR / "ml/models/best_model.joblib"

PRICING_PATH = (
    BASE_DIR / "config/aws_s3_pricing_ap_south_2.json"
)

OUTPUT_DIR = BASE_DIR / "ml/optimization/results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "storage_recommendations.csv"


# --------------------------------------------------
# 2. LOAD CONFIGURATION
# --------------------------------------------------

with open(PRICING_PATH, "r") as file:
    pricing = json.load(file)

tiers = pricing["tiers"]

HORIZON_DAYS = pricing["planning_horizon_days"]
HORIZON_MONTHS = HORIZON_DAYS / 30

RETENTION_DAYS = pricing["assumed_retention_days"]
MAX_RESTORE_HOURS = pricing["max_restore_delay_hours"]


# --------------------------------------------------
# 3. LOAD DATA AND MODEL
# --------------------------------------------------

df = pd.read_csv(
    BASE_DIR / "data/processed/ml_dataset_with_policies.csv"
)

model = joblib.load(MODEL_PATH)

TARGET = "future_access_30d"

X = df.drop(columns=["file_id", TARGET])

probabilities = model.predict_proba(X)[:, 1]

df["predicted_access_probability"] = probabilities

# Synthetic dataset does not contain current storage tier.
# Initial prototype assumes every file is currently HOT.
df["current_tier"] = "HOT"


# --------------------------------------------------
# 4. COST CALCULATION
# --------------------------------------------------

def calculate_tier_cost(file_size_mb, probability, tier_name):

    tier = tiers[tier_name]

    # Convert MiB to GiB.
    size_gib = file_size_mb / 1024

    billable_size = max(
        size_gib,
        tier["minimum_billable_size_gib"]
    )

    billable_size += tier["object_overhead_gib"]

    # Monthly storage cost.
    storage_cost_monthly = (
        billable_size * tier["storage_per_gib_month"]
    )

    # Assumption: one full-file retrieval if accessed.
    expected_retrieval_gib = probability * size_gib

    retrieval_cost_monthly = (
        expected_retrieval_gib * tier["retrieval_per_gib"]
    )

    # Expected GET request cost.
    get_request_cost_monthly = (
        probability *
        tier["get_request_per_1000"] / 1000
    )

    # Total operating cost per month.
    operating_cost_monthly = (
        storage_cost_monthly
        + retrieval_cost_monthly
        + get_request_cost_monthly
    )

    return {
        "storage_cost_monthly": storage_cost_monthly,
        "retrieval_cost_monthly": retrieval_cost_monthly,
        "get_request_cost_monthly": get_request_cost_monthly,
        "operating_cost_monthly": operating_cost_monthly,
        "billable_size_gib": billable_size
        
    }




def is_tier_eligible(policy, tier_name):

    policy_limits = {
        "INSTANT": 1 / 3600,  # 1 second in hours
        "STANDARD": 5,
        "ARCHIVE": 12
    }

    restore_time = tiers[tier_name]["restore_delay_hours"]

    return restore_time <= policy_limits[policy]



# --------------------------------------------------

# --------------------------------------------------
# 5. OPTIMIZE EACH FILE
# --------------------------------------------------

recommendations = []

for _, row in df.iterrows():

    file_id = row["file_id"]
    file_size_mb = float(row["file_size_mb"])
    probability = float(row["predicted_access_probability"])

    current_tier = row["current_tier"]
    policy = row["retrieval_policy"]

    candidate_costs = {}

    for tier_name, tier in tiers.items():

        # Check user retrieval requirement
        if not is_tier_eligible(policy, tier_name):
            continue

        # Check global restore limit
        if tier["restore_delay_hours"] > MAX_RESTORE_HOURS:
            continue

        # Check retention requirement
        if RETENTION_DAYS < tier["minimum_storage_days"]:
            continue

        costs = calculate_tier_cost(
            file_size_mb,
            probability,
            tier_name
        )

        transition_cost = 0

        if tier_name != current_tier:
            transition_cost = (
                tier["transition_request_per_1000"] / 1000
            )

        horizon_cost = (
            costs["operating_cost_monthly"] * HORIZON_MONTHS
            + transition_cost
        )

        candidate_costs[tier_name] = {
            **costs,
            "transition_cost": transition_cost,
            "horizon_cost": horizon_cost
        }

    if not candidate_costs:
        raise ValueError(
            f"No eligible storage tier for {file_id}"
        )

    # Cheapest eligible tier
    recommended_tier = min(
        candidate_costs,
        key=lambda name: candidate_costs[name]["horizon_cost"]
    )

    best = candidate_costs[recommended_tier]

    # Compare against current tier
    if current_tier in candidate_costs:

        baseline_cost = candidate_costs[current_tier]["horizon_cost"]

    else:
        baseline_cost = float("inf")

    savings = baseline_cost - best["horizon_cost"]

    if savings <= 0:
        recommended_tier = current_tier
        best = candidate_costs[current_tier]
        savings = 0

    recommendation = {
        "file_id": file_id,
        "file_type": row["file_type"],
        "file_size_mb": file_size_mb,
        "predicted_access_probability": round(probability, 4),
        "retrieval_policy": policy,
        "current_tier": current_tier,
        "recommended_tier": recommended_tier,

        "hot_cost_monthly": (
            round(candidate_costs["HOT"]["operating_cost_monthly"], 6)
            if "HOT" in candidate_costs else None
        ),

        "cool_cost_monthly": (
            round(candidate_costs["COOL"]["operating_cost_monthly"], 6)
            if "COOL" in candidate_costs else None
        ),

        "cold_cost_monthly": (
            round(candidate_costs["COLD"]["operating_cost_monthly"], 6)
            if "COLD" in candidate_costs else None
        ),

        "recommended_cost_monthly": round(
            best["operating_cost_monthly"], 6
        ),

        "transition_cost": round(
            best["transition_cost"], 8
        ),

        "estimated_horizon_savings": round(
            max(savings, 0), 6
        ),

        "recommendation_reason": (
            f"{recommended_tier} is the lowest-cost "
            f"eligible tier for {policy} policy."
        )
    }

    recommendations.append(recommendation)


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

results = pd.DataFrame(recommendations)

results.to_csv(OUTPUT_PATH, index=False)


# --------------------------------------------------
# 7. SUMMARY
# --------------------------------------------------

print("=" * 65)
print("          TIERWISE STORAGE COST OPTIMIZER")
print("=" * 65)

print("\nAWS Region:", pricing["region"])
print("Planning horizon:", HORIZON_DAYS, "days")
print("Files evaluated:", len(results))

print("\nStorage recommendation distribution:")

print(
    results["recommended_tier"]
    .value_counts()
)

print("\nTotal estimated monthly operating cost:")

print(
    f"${results['recommended_cost_monthly'].sum():.4f}"
)

print("\nTotal estimated savings over planning horizon:")

print(
    f"${results['estimated_horizon_savings'].sum():.4f}"
)

print("\nSample recommendations:")

print(
    results[
        [
            "file_id",
            "predicted_access_probability",
            "current_tier",
            "recommended_tier",
            "estimated_horizon_savings"
        ]
    ].head(15).to_string(index=False)
)

print("\nSaved:", OUTPUT_PATH)

print("\n===== OPTIMIZATION COMPLETED =====")
