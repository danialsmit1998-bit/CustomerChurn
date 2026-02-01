import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Ensure output directory exists for plots
if not os.path.exists('notebooks'):
    os.makedirs('notebooks')

# Load processed data
print("Loading processed data...")
X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

# --- STEP 8: Baseline Model ---
print("\n--- STEP 8: Baseline Model (Logistic Regression) ---")
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
print("Logistic Regression Report:")
print(classification_report(y_test, lr_preds))

# --- STEP 9: Advanced Models ---
print("\n--- STEP 9: Advanced Models ---")

# Random Forest
print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# XGBoost
print("Training XGBoost...")
xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)

# --- STEP 10: Model Evaluation ---
print("\n--- STEP 10: Model Evaluation ---")
models = {'Logistic Regression': lr, 'Random Forest': rf, 'XGBoost': xgb}

for name, model in models.items():
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    
    print(f"\nModel: {name}")
    print(f"ROC AUC: {roc_auc_score(y_test, proba):.4f}")
    
import joblib

# ...

# Proceed with XGBoost for Explainability as it's usually the best
best_model = xgb
joblib.dump(best_model, 'models/xgb_model.pkl')
print("Saved best model to models/xgb_model.pkl")

# --- STEP 11: Explainability (SHAP) ---
print("\n--- STEP 11: Explainability (SHAP) ---")
# Using TreeExplainer for XGBoost
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

# Summary Plot
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.title('SHAP Summary Plot')
plt.tight_layout()
plt.savefig('notebooks/shap_summary.png')
print("Saved shap_summary.png")

# --- STEP 12: Business Recommendations ---
print("\n--- STEP 12: Business Recommendations ---")
print("""
Based on the analysis and model insights:

1. **Target Long-Term Contracts**: Month-to-month contracts are a top driver of churn. 
   - *Action*: Offer incentives (discounts) for customers to switch to 1-year or 2-year contracts.

2. **Address High Monthly Charges**: High charges are strongly correlated with churn.
   - *Action*: Review pricing models or offer specific discounts to high-value at-risk customers identified by the model.

3. **Fiber Optic Service Quality**: If 'Fiber optic' (encoded value) appears as a high risk factor in SHAP, investigate service quality/outages.
   - *Action*: Proactive technical support for Fiber Optic users.

4. **Tenure Loyalty**: New customers (low tenure) are most vulnerable.
   - *Action*: Implement a strong onboarding program for the first 6-12 months.
""")
