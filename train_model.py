"""
Train script for Credit Card Fraud Detection (Random Forest Classifier).
Run this ONCE locally (needs credit_card_fraud_balanced.csv in the SAME folder)
to produce: model.pkl, meta.pkl

NOTE: This script must be run from the folder that contains
credit_card_fraud_balanced.csv (i.e. your "Credit Card Fraud" folder).
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score, roc_auc_score

# 1. Load data (same folder as this script)
df = pd.read_csv("credit_card_fraud_balanced.csv")

# 2. Clean
df.drop_duplicates(inplace=True)

# 3. Encode categorical columns — save each encoder so the app can
#    show the same dropdown options later.
categorical_cols = ["merchant_category", "card_type", "transaction_channel", "location", "account_status"]
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# 4. Features / target
x = df.drop(columns=["is_fraud"])
y = df["is_fraud"]
feature_columns = list(x.columns)  # exact column order the app must follow

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train Random Forest with the best params found via GridSearchCV
#    (max_depth=17, n_estimators=350) — trains fast, same result as notebook.
model = RandomForestClassifier(max_depth=17, n_estimators=350, random_state=42)
model.fit(x_train, y_train)

# 6. Evaluate
y_pred = model.predict(x_test)
print("Precision:", precision_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_pred))

# 7. Save everything the app needs
joblib.dump(model, "model.pkl")
joblib.dump({"encoders": encoders, "feature_columns": feature_columns}, "meta.pkl")

print("Saved: model.pkl, meta.pkl")
