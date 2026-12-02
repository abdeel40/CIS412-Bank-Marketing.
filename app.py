import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank Marketing Predictor", page_icon="🏦", layout="wide")

MODEL_PATH = "bank_xgboost_pipeline.pkl"
DEPLOY_THRESHOLD = 0.45

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🏦 Bank Marketing Subscription Predictor")
st.caption("CIS 412 Final Project — XGBoost demo")
st.write(
    "Enter information known **before or when placing the call**. "
    "The model estimates the customer's probability of subscribing to a term deposit."
)

with st.expander("About this demo"):
    st.write(
        "The model excludes call duration because duration is only known after the call. "
        "A 0.45 deployment threshold is used, matching the project's profit-based policy "
        "($100 illustrative value per subscription and $10 cost per call)."
    )

jobs = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
maritals = ["married", "single", "divorced", "unknown"]
educations = ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
              "professional.course", "university.degree", "unknown"]
yes_no_unknown = ["no", "yes", "unknown"]
contacts = ["cellular", "telephone"]
months = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
days = ["mon", "tue", "wed", "thu", "fri"]
poutcomes = ["nonexistent", "failure", "success"]

st.subheader("Customer profile")
c1, c2, c3 = st.columns(3)
with c1:
    age = st.number_input("Age", min_value=17, max_value=100, value=40, step=1)
    job = st.selectbox("Job", jobs, index=0)
    marital = st.selectbox("Marital status", maritals, index=0)
with c2:
    education = st.selectbox("Education", educations, index=6)
    default = st.selectbox("Credit in default?", yes_no_unknown, index=0)
    housing = st.selectbox("Housing loan?", yes_no_unknown, index=0)
with c3:
    loan = st.selectbox("Personal loan?", yes_no_unknown, index=0)
    contact = st.selectbox("Contact method", contacts, index=0)

st.subheader("Campaign history")
c1, c2, c3 = st.columns(3)
with c1:
    month = st.selectbox("Call month", months, index=2)
    day_of_week = st.selectbox("Call weekday", days, index=0)
with c2:
    campaign = st.number_input("Contacts in this campaign (including this call)", min_value=1, max_value=60, value=1, step=1)
    previous = st.number_input("Contacts before this campaign", min_value=0, max_value=20, value=0, step=1)
with c3:
    poutcome = st.selectbox("Previous campaign outcome", poutcomes, index=0)
    contacted_before = st.checkbox("Customer has a recorded previous contact", value=False)
    if contacted_before:
        pdays_input = st.number_input("Days since previous contact", min_value=0, max_value=999, value=6, step=1)
    else:
        pdays_input = 999

st.subheader("Economic conditions")
st.caption("Use values for the period being demonstrated. Defaults are representative inputs for a demo, not live economic data.")
c1, c2, c3 = st.columns(3)
with c1:
    emp_var_rate = st.number_input("Employment variation rate", value=1.1, step=0.1, format="%.2f")
    cons_price_idx = st.number_input("Consumer price index", value=93.994, step=0.001, format="%.3f")
with c2:
    cons_conf_idx = st.number_input("Consumer confidence index", value=-36.4, step=0.1, format="%.1f")
    euribor3m = st.number_input("3-month Euribor", value=4.857, step=0.001, format="%.3f")
with c3:
    nr_employed = st.number_input("Number employed (thousands)", value=5191.0, step=0.1, format="%.1f")

if st.button("Predict customer", type="primary", use_container_width=True):
    try:
        model = load_model()

        pdays = np.nan if pdays_input == 999 else float(pdays_input)
        row = pd.DataFrame([{
            "age": int(age),
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "month": month,
            "day_of_week": day_of_week,
            "campaign": int(campaign),
            "pdays": pdays,
            "previous": int(previous),
            "poutcome": poutcome,
            "emp.var.rate": float(emp_var_rate),
            "cons.price.idx": float(cons_price_idx),
            "cons.conf.idx": float(cons_conf_idx),
            "euribor3m": float(euribor3m),
            "nr.employed": float(nr_employed),
            "pdays_contacted": 0 if pdays_input == 999 else 1,
        }])

        probability = float(model.predict_proba(row)[0, 1])
        st.divider()
        st.subheader("Prediction")
        a, b = st.columns(2)
        a.metric("Subscription probability", f"{probability:.1%}")
        b.metric("Deployment threshold", f"{DEPLOY_THRESHOLD:.0%}")
        st.progress(min(max(probability, 0.0), 1.0))

        if probability >= DEPLOY_THRESHOLD:
            st.success("✅ Recommend calling this customer")
            st.write("The predicted probability is at or above the project's profit-optimized deployment threshold.")
        else:
            st.warning("⏭️ Lower priority — do not prioritize this customer")
            st.write("The predicted probability is below the project's profit-optimized deployment threshold.")

        with st.expander("Show model input"):
            st.dataframe(row, use_container_width=True, hide_index=True)
    except FileNotFoundError:
        st.error(f"Model file not found: {MODEL_PATH}. Export it from Colab and place it in the same folder as app.py.")
    except Exception as exc:
        st.exception(exc)

st.divider()
st.caption("Educational demo. The project notes that real deployment should also apply consent/do-not-call rules and human oversight.")
