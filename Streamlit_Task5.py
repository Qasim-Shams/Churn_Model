import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("churn_model.pkl")

# Set title
st.title("Customer Churn Prediction")
st.write("Enter customer details to predict the likelihood of them leaving the service.")

# Create two columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=1)
    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=95.0)
    total_charges = st.number_input("Total Charges", min_value=0.0, value=95.0)

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

# Create input dataframe
input_data = {
    'tenure': [tenure],
    'MonthlyCharges': [monthly_charges],
    'TotalCharges': [total_charges],
    'Contract': [contract],
    'InternetService': [internet_service]
}
input_df = pd.DataFrame(input_data)

# Event listener
if st.button("Predict Churn"):
    # The pipeline handles scaling and encoding automatically!
    pred = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    
    prob_churn = probabilities[1]
    prob_stay = probabilities[0]
    
    st.divider()
    
    if pred == 1:
        st.error(f"Prediction: **Customer will Churn**")
        st.write(f"Churn Probability: **{prob_churn:.2%}**")
    else:
        st.success(f"Prediction: **Customer will Stay**")
        st.write(f"Stability Probability: **{prob_stay:.2%}**")