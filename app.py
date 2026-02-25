import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Load the trained model using absolute path
model_path = os.path.join(os.path.dirname(__file__), 'loan_model.pkl')
model = joblib.load(model_path)

st.title("Loan Approval Prediction App")
st.write("Enter applicant details to predict loan approval status.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
    married = st.selectbox("Married", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    dependents = st.selectbox("Dependents", options=[0, 1, 2, 3])
    education = st.selectbox("Education", options=[0, 1], format_func=lambda x: "Graduate" if x == 0 else "Not Graduate")
    self_employed = st.selectbox("Self Employed", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    property_area = st.selectbox("Property Area", options=[0, 1, 2], format_func=lambda x: ["Rural", "Semiurban", "Urban"][x])

with col2:
    applicant_income = st.number_input("Applicant Income", min_value=0.0, value=5000.0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=0.0)
    loan_amount = st.number_input("Loan Amount", min_value=1.0, value=150.0)
    loan_term = st.number_input("Loan Amount Term (days)", min_value=1.0, value=360.0)
    credit_history = st.selectbox("Credit History", options=[0.0, 1.0], format_func=lambda x: "Good" if x == 1.0 else "Bad")

# Feature Engineering for the input
total_income = applicant_income + coapplicant_income
loan_amount_log = np.log(loan_amount)

# Create a dataframe for prediction
input_data = pd.DataFrame({
    'Gender': [gender],
    'Married': [married],
    'Dependents': [dependents],
    'Education': [education],
    'Self_Employed': [self_employed],
    'Property_Area': [property_area],
    'ApplicantIncome': [applicant_income],
    'CoapplicantIncome': [coapplicant_income],
    'LoanAmount': [loan_amount],
    'Loan_Amount_Term': [loan_term],
    'Credit_History': [credit_history],
    'TotalIncome': [total_income],
    'LoanAmount_log': [loan_amount_log]
})

if st.button("Predict Loan Status"):
    prediction = model.predict(input_data)
    
    if prediction[0] == 1:
        st.success("Congratulations! The loan is likely to be APPROVED.")
    else:
        st.error("Sorry, the loan is likely to be REJECTED.")

st.sidebar.write("### Model Info")
st.sidebar.write("Algorithm: Logistic Regression")
st.sidebar.write("Accuracy: ~75%")
