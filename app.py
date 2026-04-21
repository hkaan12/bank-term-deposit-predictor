
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Bank Subscription Predictor", layout="wide")
st.title("Bank Term Deposit Prediction App")
st.markdown("Enter customer information below to estimate whether the client will subscribe to a term deposit.")

# Load saved files
model = joblib.load("final_logistic_model.pkl")
numeric_features = joblib.load("numeric_features.pkl")
categorical_features = joblib.load("categorical_features.pkl")
input_columns = joblib.load("input_columns.pkl")
category_options = joblib.load("category_options.pkl")

st.sidebar.header("Customer Information")

user_input = {}

hidden_default_values = {
    "emp.var.rate": 1.10,
    "cons.price.idx": 93.99,
    "cons.conf.idx": -36.40,
    "euribor3m": 4.86,
    "nr.employed": 5191.0
}

visible_default_numeric_values = {
    "age": 40,
    "duration": 180,
    "campaign": 1,
    "pdays": 999,
    "previous": 0
}

pretty_labels = {
    "age": "Age",
    "job": "Job",
    "marital": "Marital Status",
    "education": "Education",
    "default": "Has Credit in Default?",
    "housing": "Has Housing Loan?",
    "loan": "Has Personal Loan?",
    "contact": "Contact Type",
    "month": "Last Contact Month",
    "day_of_week": "Day of Week",
    "duration": "Last Contact Duration (seconds)",
    "campaign": "Number of Contacts During This Campaign",
    "pdays": "Days Since Previous Contact (999 = not previously contacted)",
    "previous": "Number of Previous Contacts",
    "poutcome": "Previous Campaign Outcome"
}

for col in input_columns:
    if col in ["contacted_before", "previous_contacts_exist"]:
        continue

    if col in hidden_default_values:
        user_input[col] = hidden_default_values[col]
        continue

    label = pretty_labels.get(col, col)

    if col in numeric_features:
        default_value = visible_default_numeric_values.get(col, 0)

        if isinstance(default_value, float):
            user_input[col] = st.sidebar.number_input(label, value=float(default_value))
        else:
            user_input[col] = st.sidebar.number_input(label, value=int(default_value), step=1)

    elif col in categorical_features:
        options = category_options[col]
        default_index = 0
        if "unknown" in options:
            default_index = options.index("unknown")
        user_input[col] = st.sidebar.selectbox(label, options, index=default_index)

user_input["contacted_before"] = 0 if user_input["pdays"] == 999 else 1
user_input["previous_contacts_exist"] = 1 if user_input["previous"] > 0 else 0

user_df = pd.DataFrame([user_input])
user_df = user_df[input_columns]

show_preview = st.checkbox("Show input preview")

if show_preview:
    st.subheader("Input Preview")
    st.dataframe(user_df)

if st.button("Predict"):
    prediction = model.predict(user_df)[0]
    probability = model.predict_proba(user_df)[0][1]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(f"The customer is likely to subscribe. Probability: {probability:.2%}")
    else:
        st.warning(f"The customer is unlikely to subscribe. Probability of subscription: {probability:.2%}")
