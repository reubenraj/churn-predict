import streamlit as st
import joblib
import numpy as np
import pandas as pd


st.set_page_config(page_title="Churn Predictor", page_icon=":bar_chart:", layout="wide")
st.title("Churn Predictor")
st.markdown(""
            "Enter Customer details below to predict the likelihood of churn."
            "")
# --- Section 1: Account Information ---
st.subheader("Account Information")
subscription_plan = st.selectbox("Subscription Plan", ["Starter", "Professional", "Enterprise"])
tenure_months = st.slider("Tenure (months)", min_value=1, max_value=60, value=12)
company_size = st.selectbox("Company Size", ["1-10", "11-50", "51-200", "201-1000", "1000+"])

# --- Section 2: User Behavior ---
st.subheader("User Behavior")
login_frequency = st.slider("Number of Logins (last month)", min_value=0, max_value=100, value=10)
features_used = st.slider("Number of Features Used", min_value=1, max_value=15, value=5)
support_tickets = st.slider("Support Tickets (last 90 days)", min_value=0, max_value=10, value=1)

# --- Section 3: Engagement Metrics ---
st.subheader("📣 Engagement Metrics")
email_open_rate = st.slider("Email Open Rate (%)", min_value=0.0, max_value=100.0, value=40.0, step=0.1)
in_app_actions = st.slider("In-App Actions (per week)", min_value=0.0, max_value=50.0, value=10.0, step=0.1)
onboarding_completion = st.slider("Onboarding Completion (%)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)

# --- Section 4: Financial Data ---
st.subheader("💳 Financial Data")
has_billing_issue = st.selectbox("Has Billing Issue?", ["No", "Yes"])
payment_failures = st.slider("Payment Failures (last 6 months)", min_value=0, max_value=5, value=0)
upgrades = st.slider("Number of Upgrades", min_value=0, max_value=3, value=0)
downgrades = st.slider("Number of Downgrades", min_value=0, max_value=2, value=0)

# Predict button
st.markdown("---")
predict_button = st.button("🔮 Predict Churn Risk")


if predict_button:
    model = joblib.load('model/churn_model.joblib')
    le_plan = joblib.load('model/label_encoder_plan.joblib')
    le_size = joblib.load('model/label_encoder_size.joblib')
    
    plan_encoded =le_plan.transform([subscription_plan])[0]
    size_encoded = le_size.transform([company_size])[0]
    billing_encoded = 1 if has_billing_issue == "Yes" else 0
    
    input_data = pd.DataFrame([
        [
            plan_encoded,
            tenure_months,
            size_encoded,
            login_frequency,
            features_used,
            support_tickets,
            email_open_rate,
            in_app_actions,
            onboarding_completion,
            billing_encoded,
            payment_failures,
            upgrades,
            downgrades
        ]
    ], columns=[
        'subscription_plan', 'tenure_months', 'company_size',
        'login_frequency_per_week', 'features_used_count',
        'support_tickets_last_90d', 'email_open_rate_pct',
        'in_app_actions_per_week', 'onboarding_completion_pct',
        'has_billing_issue', 'payment_failures_last_6m',
        'upgrades_count', 'downgrades_count'
    ])
    churn_probability = model.predict_proba(input_data)[0][1] * 100
    st.write("Churn Probability:", churn_probability)

