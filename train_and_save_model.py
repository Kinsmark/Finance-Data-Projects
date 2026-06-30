"""
train_and_save_model.py

Run this ONCE to train the churn model and save it to disk.
After this runs successfully, app.py loads the saved files instantly —
no retraining needed every time someone opens the dashboard.

Before running:
  1. Download the Telco Customer Churn CSV from Kaggle:
     https://www.kaggle.com/datasets/blastchar/telco-customer-churn
  2. Place it in this same folder as 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
  3. Run:  python train_and_save_model.py
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("Loading data...")
df = pd.read_csv('Telco_Customer_Churn.csv')

# --- Clean (same steps as Project 1) ---
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])
df = df.drop(columns=['customerID'])

# --- Encode ---
yes_no_cols = [
    'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
    'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
]
for col in yes_no_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0, 'No phone service': 0, 'No internet service': 0})

df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
df['Churn']  = df['Churn'].map({'Yes': 1, 'No': 0})

df = pd.get_dummies(df, columns=['Contract', 'InternetService', 'PaymentMethod'],
                     drop_first=True)

# --- Train ---
X = df.drop(columns=['Churn'])
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

train_acc = rf.score(X_train, y_train)
test_acc  = rf.score(X_test, y_test)
print(f"Train accuracy: {train_acc:.3f}")
print(f"Test accuracy : {test_acc:.3f}")

# --- Save everything the app needs ---
joblib.dump(rf, 'churn_model.pkl')
joblib.dump(list(X_train.columns), 'model_columns.pkl')

# Save median/default values for each column — used to pre-fill
# any input the dashboard doesn't explicitly collect (keeps the
# dashboard simple while still producing valid predictions)
defaults = X_train.median().to_dict()
joblib.dump(defaults, 'model_defaults.pkl')

print()
print("Saved 3 files:")
print("  churn_model.pkl     — the trained Random Forest")
print("  model_columns.pkl   — exact column order the model expects")
print("  model_defaults.pkl  — median values for unused columns")
print()
print("You can now run: streamlit run app.py")
