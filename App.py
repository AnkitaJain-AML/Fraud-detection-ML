import streamlit as st
import pandas as pd
import joblib

# Load the saved model
model = joblib.load("fraud_model.pkl")

# Title of the website
st.title("Fraud Detection App")
st.write("Enter the transaction details and click Predict.")

# Input boxes
tx_type = st.selectbox("Transaction Type", ["TRANSFER", "CASH_OUT"])
amount = st.number_input("Amount", min_value=0.0, value=1000.0)
oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value=10000.0)
newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value=9000.0)
oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0)
newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value=0.0)

# When the Predict button is clicked
if st.button("Predict"):
    # Put the inputs in the same shape as the training data
    row = pd.DataFrame([{
        "type": 1 if tx_type == "TRANSFER" else 0,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
        "balanceDiffOrig": oldbalanceOrg - newbalanceOrig,
        "balanceDiffDest": newbalanceDest - oldbalanceDest,
    }])

    prediction = model.predict(row)[0]
    chance = model.predict_proba(row)[0][1] * 100

    st.subheader(f"Prediction: {prediction}")
    st.write(f"Fraud score: {chance:.1f}%")

    if prediction == 1:
        st.error("This transaction looks like FRAUD")
    else:
        st.success("This transaction looks like it is not a fraud")
