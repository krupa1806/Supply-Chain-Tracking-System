"""
Train and export the Fraud Detection model for the
Blockchain-Enabled Supply Chain Tracking System.

Run this once to (re)generate model.pkl / encoders.pkl / feature_columns.pkl
used by app.py (the Streamlit deployment).
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
df = pd.read_csv("trust_chain_dataset.csv")
df.columns = df.columns.str.strip()

# ---------------------------------------------------------
# 2. Clean data (mirrors the notebook)
# ---------------------------------------------------------
for col in df.select_dtypes(include=["float64", "int64"]).columns:
    df[col] = df[col].fillna(df[col].mean())

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# ---------------------------------------------------------
# 3. Keep only the business features that a real-time form
#    can realistically supply (drop IDs / hashes / GPS / timestamp
#    since they are either identifiers or need transaction history)
# ---------------------------------------------------------
FEATURE_COLUMNS = [
    "Location",
    "Temperature",
    "Humidity",
    "Order Amount",
    "Quantity Shipped",
    "Order Status",
    "Payment Status",
    "Time to Delivery",
    "Quantity Mismatch",
    "Smart Contract Status",
    "Compliance Check",
]
TARGET_COLUMN = "Fraud Indicator"

df = df[FEATURE_COLUMNS + [TARGET_COLUMN]]

# ---------------------------------------------------------
# 4. Encode categorical columns (store encoders for reuse in the app)
# ---------------------------------------------------------
CATEGORICAL_COLUMNS = ["Location", "Order Status", "Payment Status", "Smart Contract Status"]

encoders = {}
for col in CATEGORICAL_COLUMNS:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# ---------------------------------------------------------
# 5. Train / test split
# ---------------------------------------------------------
X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------
# 6. Train RandomForestClassifier
# ---------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=100, max_depth=12, random_state=42, class_weight="balanced"
)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 7. Evaluate
# ---------------------------------------------------------
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------------
# 8. Save artifacts for the Streamlit app
# ---------------------------------------------------------
joblib.dump(model, "model.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(FEATURE_COLUMNS, "feature_columns.pkl")

print("\nSaved: model.pkl, encoders.pkl, feature_columns.pkl")
