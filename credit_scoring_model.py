# ============================================================
# TASK 1 – CREDIT SCORING MODEL (CodeAlpha ML Internship)
# ============================================================

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ============================================================
# 1. LOAD OR GENERATE DATASET
# ============================================================

DATA_PATH = "credit_data.csv"

if not os.path.exists(DATA_PATH):
    # Generate synthetic dataset for demo
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        "age": np.random.randint(21, 65, n),
        "income": np.random.randint(20000, 100000, n),
        "loan_amount": np.random.randint(1000, 30000, n),
        "gender": np.random.choice(["Male", "Female"], n),
        "marital_status": np.random.choice(["Single", "Married", "Divorced"], n),
        "education": np.random.choice(["Graduate", "Undergraduate", "Postgraduate"], n),
        "employment_status": np.random.choice(["Employed", "Unemployed", "Self-Employed"], n),
        "credit_history": np.random.choice(["Good", "Bad"], n),
        "loan_purpose": np.random.choice(["Car", "Home", "Education", "Personal"], n),
    })
    # Synthetic rule for default
    df["default"] = (
        (df["loan_amount"] / df["income"] > 0.4)
        | (df["credit_history"] == "Bad")
        | ((df["employment_status"] == "Unemployed") & (df["income"] < 40000))
    ).astype(int)
    df.to_csv(DATA_PATH, index=False)
    print(f"Synthetic dataset created → {DATA_PATH}")
else:
    print(f"Using existing dataset: {DATA_PATH}")

# ============================================================
# 2. DATA PREPARATION
# ============================================================

df = pd.read_csv(DATA_PATH)
print("\n--- Dataset Info ---")
print(df.info())
print(df.head())

target = "default"
X = df.drop(target, axis=1)
y = df[target]

# Identify feature types
num_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_features = X.select_dtypes(include=["object"]).columns.tolist()

# ============================================================
# 3. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# ============================================================
# 4. PREPROCESSING PIPELINES
# ============================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, num_features),
    ("cat", categorical_pipeline, cat_features)
])

# ============================================================
# 5. MODEL PIPELINE
# ============================================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# ============================================================
# 6. TRAIN MODEL
# ============================================================

print("\nTraining model...")
model.fit(X_train, y_train)
print("✅ Training completed.")

# ============================================================
# 7. EVALUATION
# ============================================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# Plot confusion matrix
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Plot ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, color='blue', label='ROC Curve')
plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

# ============================================================
# 8. FEATURE IMPORTANCES
# ============================================================

clf = model.named_steps["classifier"]
# Extract feature names from transformer
ohe = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
cat_names = ohe.get_feature_names_out(cat_features)
feature_names = np.concatenate([num_features, cat_names])
importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(importances.head(10))

plt.figure(figsize=(8,5))
importances.head(10).plot(kind="barh")
plt.gca().invert_yaxis()
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

# ============================================================
# 9. SAVE MODEL
# ============================================================

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/credit_scoring_model.pkl")
print("\n💾 Model saved → models/credit_scoring_model.pkl")

print("\n✅ Task 1 Completed Successfully!")
# ============================================================
