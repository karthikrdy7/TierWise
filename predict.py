
import joblib
import pandas as pd

# Load trained model
model = joblib.load(
    "saved_models/best_model.pkl"
)

# New file information
new_file = {
    "file_size_mb": 50,
    "file_type": "PDF",
    "total_accesses": 100,
    "accesses_7d": 20,
    "accesses_30d": 50,
    "accesses_90d": 90,
    "days_since_last_access": 1,
    "upload_age_days": 120,
    "accesses_previous_7d": 10,
    "access_trend": 10
}

# Convert into DataFrame
input_data = pd.DataFrame([new_file])

# Predict probability
probability = model.predict_proba(
    input_data
)[0][1]

# Classification
prediction = "HOT" if probability >= 0.5 else "COLD"

print("\n========== TIERWISE PREDICTION ==========")

print("File Type:", new_file["file_type"])

print("Access Probability:", round(probability * 100, 2), "%")

print("Predicted Category:", prediction)

print("=========================================")
