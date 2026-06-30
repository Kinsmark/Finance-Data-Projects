"""
app.py

Customer Churn Risk Dashboard — Streamlit app

Run locally with:
    streamlit run app.py

Requires churn_model.pkl, model_columns.pkl, and model_defaults.pkl
in the same folder (created by train_and_save_model.py).
"""

import streamlit as st
import pandas as pd
import joblib

# ── Page setup ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ── Load the saved model and metadata (cached so it only loads once) ──
@st.cache_resource
def load_model_files():
    model = joblib.load('churn_model.pkl')
    columns = joblib.load('model_columns.pkl')
    defaults = joblib.load('model_defaults.pkl')
    return model, columns, defaults

model, MODEL_COLUMNS, DEFAULTS = load_model_files()

# ── Header ──────────────────────────────────────────────────────────
st.title("Customer churn risk predictor")
st.caption(
    "Enter a customer's details to estimate their likelihood of cancelling. "
    "Built on a Random Forest model trained on 7,000+ telecom customers."
)

# ── Sidebar — input form ───────────────────────────────────────────
st.sidebar.header("Customer details")

tenure = st.sidebar.slider(
    "Tenure (months as customer)", min_value=0, max_value=72, value=12
)
monthly_charges = st.sidebar.number_input(
    "Monthly charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=1.0
)
total_charges = st.sidebar.number_input(
    "Total charges to date ($)", min_value=0.0, max_value=10000.0,
    value=float(tenure * monthly_charges), step=10.0
)

contract = st.sidebar.selectbox(
    "Contract type", ["Month-to-month", "One year", "Two year"]
)
internet_service = st.sidebar.selectbox(
    "Internet service", ["DSL", "Fiber optic", "No"]
)
payment_method = st.sidebar.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

st.sidebar.divider()

senior_citizen = st.sidebar.checkbox("Senior citizen")
partner = st.sidebar.checkbox("Has partner")
dependents = st.sidebar.checkbox("Has dependents")
paperless_billing = st.sidebar.checkbox("Paperless billing", value=True)
tech_support = st.sidebar.checkbox("Has tech support")

predict_clicked = st.sidebar.button("Predict churn risk", type="primary", use_container_width=True)

# ── Build the input row, matching training columns exactly ────────
def build_input_row():
    # Start from the median defaults for every column the model expects
    # so any feature we don't explicitly collect still has a sane value.
    row = DEFAULTS.copy()

    row['tenure']         = tenure
    row['MonthlyCharges']  = monthly_charges
    row['TotalCharges']    = total_charges
    row['SeniorCitizen']   = int(senior_citizen)
    row['Partner']         = int(partner)
    row['Dependents']      = int(dependents)
    row['PaperlessBilling']= int(paperless_billing)
    row['TechSupport']     = int(tech_support)

    # One-hot columns — set to 0 first, then set the active one to 1
    for col in MODEL_COLUMNS:
        if col.startswith('Contract_'):
            row[col] = 0
        if col.startswith('InternetService_'):
            row[col] = 0
        if col.startswith('PaymentMethod_'):
            row[col] = 0

    contract_col = f'Contract_{contract}'
    if contract_col in MODEL_COLUMNS:
        row[contract_col] = 1

    internet_col = f'InternetService_{internet_service}'
    if internet_col in MODEL_COLUMNS:
        row[internet_col] = 1

    payment_col = f'PaymentMethod_{payment_method}'
    if payment_col in MODEL_COLUMNS:
        row[payment_col] = 1

    # Build the DataFrame and reorder columns to EXACTLY match training.
    # This line prevents the silent wrong-prediction bug from Lesson 5.
    input_df = pd.DataFrame([row])
    input_df = input_df[MODEL_COLUMNS]
    return input_df

# ── Run prediction and display results ─────────────────────────────
if predict_clicked:
    input_df = build_input_row()
    churn_proba = model.predict_proba(input_df)[0, 1]
    annual_value = monthly_charges * 12

    st.subheader("Prediction result")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Churn risk", f"{churn_proba*100:.0f}%")
    with col2:
        if churn_proba >= 0.7:
            risk_label = "High"
        elif churn_proba >= 0.4:
            risk_label = "Medium"
        else:
            risk_label = "Low"
        st.metric("Risk band", risk_label)
    with col3:
        st.metric("Annual value", f"${annual_value:,.0f}")

    if churn_proba >= 0.7:
        st.error(
            f"High risk ({churn_proba*100:.0f}%) — recommend immediate retention "
            f"outreach. Consider a discount or contract upgrade offer."
        )
    elif churn_proba >= 0.4:
        st.warning(
            f"Medium risk ({churn_proba*100:.0f}%) — monitor this account. "
            f"A proactive check-in call may help."
        )
    else:
        st.success(
            f"Low risk ({churn_proba*100:.0f}%) — no action needed at this time."
        )

    st.divider()

    # ── Feature importance for this prediction ─────────────────────
    st.subheader("What's driving this prediction")

    importances = pd.Series(
        model.feature_importances_, index=MODEL_COLUMNS
    ).sort_values(ascending=False).head(8)

    st.bar_chart(importances)

    st.caption(
        "These are the features the model relies on most heavily overall. "
        "Tenure and monthly charges typically dominate — newer, higher-paying "
        "customers carry the highest churn risk."
    )

    with st.expander("View raw input data sent to the model"):
        st.dataframe(input_df)

else:
    st.info("Fill in the customer details on the left, then click **Predict churn risk**.")

# ── Footer ──────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: Random Forest trained on the IBM Telco Customer Churn dataset. "
    "This is a portfolio demonstration project — not connected to live customer data."
)
