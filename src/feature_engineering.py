import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# --- STEP 4: Data Cleaning ---
print("--- STEP 4: Data Cleaning ---")
df = pd.read_csv('data/telco_churn.csv')

# 4.1 Fix Data Types (TotalCharges to numeric)
# Force ' ' to NaN then drop
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# 4.2 Handle Missing Values
missing_before = df.isnull().sum().sum()
print(f"Missing values before drop: {missing_before}")
df.dropna(inplace=True)
print(f"Missing values after drop: {df.isnull().sum().sum()}")

# --- STEP 5: Encoding Categorical Features ---
print("\n--- STEP 5: Encoding ---")
categorical = df.select_dtypes(include='object').columns.tolist()
# Remove target from categorical if it's there (it is)
if 'Churn' in categorical:
    categorical.remove('Churn')
# Remove customerID
if 'customerID' in categorical:
    categorical.remove('customerID')

print(f"Encoding columns: {categorical}")

import joblib

# ... (imports)

# ... (Step 4 cleaning)

# --- STEP 5: Encoding Categorical Features ---
print("\n--- STEP 5: Encoding ---")
categorical = df.select_dtypes(include='object').columns.tolist()
# Remove target from categorical if it's there (it is)
if 'Churn' in categorical:
    categorical.remove('Churn')
# Remove customerID
if 'customerID' in categorical:
    categorical.remove('customerID')

print(f"Encoding columns: {categorical}")

encoders = {}
for col in categorical:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Save encoders
if not os.path.exists('models'):
    os.makedirs('models')
joblib.dump(encoders, 'models/encoders.pkl')
print("Saved encoders to models/encoders.pkl")

# Encode Target separately
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# --- STEP 6: Feature Engineering ---
print("\n--- STEP 6: Feature Engineering ---")
# 6.1 AvgMonthlySpend
df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 1)
# 6.2 Is_Long_Term
df['Is_Long_Term'] = (df['tenure'] > 12).astype(int)

print("New features created: AvgMonthlySpend, Is_Long_Term")

# --- STEP 7: Train-Test Split ---
print("\n--- STEP 7: Train-Test Split ---")
X = df.drop(['Churn', 'customerID'], axis=1) # Drop ID and Target
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Save processed data
if not os.path.exists('data/processed'):
    os.makedirs('data/processed')

X_train.to_csv('data/processed/X_train.csv', index=False)
X_test.to_csv('data/processed/X_test.csv', index=False)
y_train.to_csv('data/processed/y_train.csv', index=False)
y_test.to_csv('data/processed/y_test.csv', index=False)
print("Saved processed datasets to data/processed/")
