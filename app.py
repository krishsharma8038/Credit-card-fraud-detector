"""
Streamlit app for Credit Card Fraud Detection.
Loads model.pkl, meta.pkl (produced by train_model.py)
"""

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳")

@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    meta = joblib.load("meta.pkl")
    return model, meta["encoders"], meta["feature_columns"]

model, encoders, feature_columns = load_artifacts()

st.title("💳 Credit Card Fraud Detector")
st.caption("Random Forest Classifier")

with st.form("fraud_form"):
    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Amount", min_value=0.0, value=100.0)
        transaction_hour = st.number_input("Transaction Hour (0-23)", min_value=0, max_value=23, value=12, step=1)
        merchant_category = st.selectbox("Merchant Category", options=list(encoders["merchant_category"].classes_))
        card_type = st.selectbox("Card Type", options=list(encoders["card_type"].classes_))
        transaction_channel = st.selectbox("Transaction Channel", options=list(encoders["transaction_channel"].classes_))
        location = st.selectbox("Location", options=list(encoders["location"].classes_))

    with col2:
        distance_from_home_km = st.number_input("Distance from Home (km)", min_value=0.0, value=5.0)
        prev_transactions_24hr = st.number_input("Previous Transactions (24hr)", min_value=0, value=3, step=1)
        card_age_months = st.number_input("Card Age (months)", min_value=0, value=24, step=1)
        customer_age = st.number_input("Customer Age", min_value=18, value=30, step=1)
        credit_score = st.number_input("Credit Score", min_value=0, value=650, step=1)
        account_status = st.selectbox("Account Status", options=list(encoders["account_status"].classes_))

    submitted = st.form_submit_button("Check for Fraud")

if submitted:
    row = {
        "amount": amount,
        "transaction_hour": transaction_hour,
        "merchant_category": encoders["merchant_category"].transform([merchant_category])[0],
        "card_type": encoders["card_type"].transform([card_type])[0],
        "transaction_channel": encoders["transaction_channel"].transform([transaction_channel])[0],
        "location": encoders["location"].transform([location])[0],
        "distance_from_home_km": distance_from_home_km,
        "prev_transactions_24hr": prev_transactions_24hr,
        "card_age_months": card_age_months,
        "customer_age": customer_age,
        "credit_score": credit_score,
        "account_status": encoders["account_status"].transform([account_status])[0],
    }

    # Build row in the exact column order the model was trained on
    input_df = pd.DataFrame([[row[c] for c in feature_columns]], columns=feature_columns)
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"🚨 FRAUD DETECTED (confidence: {probability * 100:.1f}%)")
    else:
        st.success(f"✅ Not Fraud (fraud probability: {probability * 100:.1f}%)")
