import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Ensure output directory exists for plots
if not os.path.exists('notebooks'):
    os.makedirs('notebooks')

print("Loading dataset...")
df = pd.read_csv('data/telco_churn.csv')

# --- STEP 2: Load Data & First Look ---
print("\n--- STEP 2: First Look ---")
print("First 5 rows:")
print(df.head())

print("\nData Info:")
print(df.info())

print("\nData Description:")
print(df.describe())

# --- STEP 3: EDA ---
print("\n--- STEP 3: Exploratory Data Analysis ---")

# 3.1 Check Target Balance
target_balance = df['Churn'].value_counts(normalize=True)
print("\nTarget Balance (Churn):")
print(target_balance)

if target_balance['No'] > 0.6: # Rough threshold
    print("📌 Insight: Churn is imbalanced. Accuracy alone will be misleading.")

# 3.2 Categorical vs Numerical
categorical = df.select_dtypes(include='object').columns.tolist()
numerical = df.select_dtypes(exclude='object').columns.tolist()

print(f"\nCategorical Features: {categorical}")
print(f"Numerical Features: {numerical}")

# 3.3 Key Visual Analysis
print("\nGenerating Plots...")

# Churn vs Contract
plt.figure(figsize=(8, 6))
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title('Churn by Contract Type')
plt.savefig('notebooks/churn_by_contract.png')
print("Saved churn_by_contract.png")

# Churn vs MonthlyCharges
plt.figure(figsize=(8, 6))
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title('Monthly Charges by Churn Status')
plt.savefig('../notebooks/churn_by_monthly_charges.png')
print("Saved churn_by_monthly_charges.png")

# Churn vs Tenure
plt.figure(figsize=(8, 6))
sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack')
plt.title('Tenure Distribution by Churn')
plt.savefig('../notebooks/churn_by_tenure.png')
print("Saved churn_by_tenure.png")

print("\n📌 Insights:")
print("- Month-to-month customers churn more (see churn_by_contract.png)")
print("- High monthly charges increase churn (see churn_by_monthly_charges.png)")
print("- Long tenure reduces churn (see churn_by_tenure.png)")
