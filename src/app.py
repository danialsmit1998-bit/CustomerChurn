import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load artifacts
model = joblib.load('models/xgb_model.pkl')
encoders = joblib.load('models/encoders.pkl')

st.title("Customer Churn Prediction App")
st.write("Enter customer details to predict the likelihood of churn.")

# Input form
with st.form("churn_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", ["0", "1"]) # 0=No, 1=Yes
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        
    with col2:
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=500.0)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    # 1. Create DataFrame
    data = {
        'gender': gender,
        'SeniorCitizen': int(senior_citizen),
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    
    input_df = pd.DataFrame([data])
    
    # 2. Feature Engineering
    input_df['AvgMonthlySpend'] = input_df['TotalCharges'] / (input_df['tenure'] + 1)
    input_df['Is_Long_Term'] = (input_df['tenure'] > 12).astype(int)
    
    # 3. Encoding
    for col, le in encoders.items():
        if col in input_df.columns:
            # Handle unseen labels carefully (though here inputs are fixed)
            try:
                input_df[col] = le.transform(input_df[col])
            except ValueError:
                # Fallback or error
                st.error(f"Unknown value in {col}")
                
    # 4. Predict
    # Ensure correct column order
    expected_cols = model.get_booster().feature_names
    input_df = input_df[expected_cols]
    
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"🚨 High Churn Risk! (Probability: {probability:.2%})")
        st.write("Recommendation: Offer a discount or longer contract.")
    else:
        st.success(f"✅ Low Churn Risk (Probability: {probability:.2%})")
        st.write("Recommendation: Keep engaging with loyalty programs.")
