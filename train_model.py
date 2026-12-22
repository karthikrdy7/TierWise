
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.model_selection import train_test_split


# ==========================================
# 1. CREATE PROJECT FOLDERS
# ==========================================

os.makedirs("saved_models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading TierWise dataset...")

data = pd.read_csv("file_access_dataset.csv")

print("\nDataset:")
print(data)

print("\nDataset information:")
print(data.info())


# ==========================================
# 3. DATA CLEANING
# ==========================================

# Remove duplicate records
data = data.drop_duplicates()

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Remove rows with missing values
data = data.dropna()

# Check target values
if not set(data["accessed_next_7d"].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

# Check that both classes exist
if data["accessed_next_7d"].nunique() < 2:
    raise ValueError("Dataset must contain both hot and cold files.")


# ==========================================
# 4. DEFINE FEATURES AND TARGET
# ==========================================

X = data.drop("accessed_next_7d", axis=1)

y = data["accessed_next_7d"]

numeric_features = [
    "file_size_mb",
    "total_accesses",
    "accesses_7d",
    "accesses_30d",
    "accesses_90d",
    "days_since_last_access",
    "upload_age_days",
    "accesses_previous_7d",
    "access_trend"
]

categorical_features = [
    "file_type"
]

# Check expected columns
expected_features = set(
    numeric_features + categorical_features
)

if set(X.columns) != expected_features:
    raise ValueError("Dataset columns do not match expected features.")

# Validate numerical features
for column in numeric_features:
    X[column] = pd.to_numeric(X[column], errors="raise")


# ==========================================
# 5. TRAIN AND TEST SPLIT
# ==========================================

# This tiny example dataset is only for
# testing the pipeline.
#
# For a real project, use chronological
# training, validation and testing.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. DATA PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),

        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# ==========================================
# 7. DEFINE ML ALGORITHMS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42
    )
}


# ==========================================
# 8. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}

for name, algorithm in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)
    print("=" * 50)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    ) if y_test.nunique() == 2 else float("nan")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Store results
    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = pipeline


# ==========================================
# 9. MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)


# ==========================================
# 10. SELECT BEST MODEL
# ==========================================

# Demonstration only:
# For a real project, choose using validation
# performance, not the test-set performance.

best_model_name = comparison.sort_values(
    by="F1 Score",
    ascending=False
).iloc[0]["Algorithm"]

best_model = trained_models[best_model_name]

print("\nBest model:", best_model_name)


# ==========================================
# 11. SAVE MODELS
# ==========================================

joblib.dump(
    trained_models,
    "saved_models/tierwise_models.pkl"
)

joblib.dump(
    best_model,
    "saved_models/best_model.pkl"
)

print("\nModels saved successfully!")


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Cold", "Hot"],
    yticklabels=["Cold", "Hot"]
)

plt.title("TierWise Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png"
)

plt.show()


# ==========================================
# 13. FEATURE IMPORTANCE
# ==========================================

rf_model = trained_models["Random Forest"]

rf_classifier = rf_model.named_steps["classifier"]

feature_names = (
    rf_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_classifier.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.savefig(
    "results/feature_importance.png"
)

plt.show()


# ==========================================
# 14. FINAL MESSAGE
# ==========================================

print("\n" + "=" * 50)

print("TIERWISE ML TRAINING COMPLETED")

print("Selected Model:", best_model_name)

print("Saved Model: saved_models/best_model.pkl")

print("Results Folder: results/")

print("=" * 50)
