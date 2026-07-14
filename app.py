import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Supply Chain Fraud Detector",
    page_icon="📦",
    layout="centered",
)

# ---------------------------------------------------------
# Load model + encoders (cached so it only loads once)
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    encoders = joblib.load("encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, encoders, feature_columns


model, encoders, feature_columns = load_artifacts()

st.title("📦 Blockchain Supply Chain — Fraud Detector")
st.write(
    "Enter transaction details below to predict whether it is likely to be **fraudulent**."
)

with st.form("transaction_form"):
    col1, col2 = st.columns(2)

    with col1:
        location = st.selectbox("Location", encoders["Location"].classes_)
        order_status = st.selectbox("Order Status", encoders["Order Status"].classes_)
        payment_status = st.selectbox("Payment Status", encoders["Payment Status"].classes_)
        smart_contract_status = st.selectbox(
            "Smart Contract Status", encoders["Smart Contract Status"].classes_
        )
        compliance_check = st.selectbox("Compliance Check", [0, 1])

    with col2:
        temperature = st.number_input("Temperature (°C)", value=12.5, step=0.1)
        humidity = st.number_input("Humidity (%)", value=60.0, step=0.1)
        order_amount = st.number_input("Order Amount", value=1500, step=1)
        quantity_shipped = st.number_input("Quantity Shipped", value=100, step=1)
        time_to_delivery = st.number_input("Time to Delivery (days)", value=5, step=1)
        quantity_mismatch = st.number_input("Quantity Mismatch", value=0, step=1)

    submitted = st.form_submit_button("Predict Fraud Risk")

if submitted:
    row = {
        "Location": encoders["Location"].transform([location])[0],
        "Temperature": temperature,
        "Humidity": humidity,
        "Order Amount": order_amount,
        "Quantity Shipped": quantity_shipped,
        "Order Status": encoders["Order Status"].transform([order_status])[0],
        "Payment Status": encoders["Payment Status"].transform([payment_status])[0],
        "Time to Delivery": time_to_delivery,
        "Quantity Mismatch": quantity_mismatch,
        "Smart Contract Status": encoders["Smart Contract Status"].transform(
            [smart_contract_status]
        )[0],
        "Compliance Check": compliance_check,
    }

    X_new = pd.DataFrame([row])[feature_columns]

    prediction = model.predict(X_new)[0]
    probability = model.predict_proba(X_new)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ **Fraud Likely** — risk score: {probability:.1%}")
    else:
        st.success(f"✅ **Transaction looks legitimate** — risk score: {probability:.1%}")

    with st.expander("See input sent to model"):
        st.dataframe(X_new)

st.divider()
st.caption(
    "Model: RandomForestClassifier trained on trust_chain_dataset.csv. "
    "This is a demo/prototype — do not use for real compliance decisions without further validation."
)
