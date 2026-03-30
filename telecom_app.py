import streamlit as st
import pandas as pd
import joblib
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'churn_model.pkl')
COLUMNS_PATH = os.path.join(BASE_DIR, 'models', 'model_columns.pkl')

# Load
@st.cache_resource
def load_assets():
    if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
        return joblib.load(MODEL_PATH), joblib.load(COLUMNS_PATH)
    return None, None

model, model_columns = load_assets()

st.title("Telecom Churn Analysis")

if model is None:
    st.error("Model not found. Run training script first.")
else:
    with st.form("my_form"):
        tenure = st.slider("Tenure", 0, 72, 12)
        monthly = st.number_input("Monthly Charges", 0.0, 150.0, 70.0)
        total = st.number_input("Total Charges", 0.0, 10000.0, 800.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        submit = st.form_submit_button("Predict")

    if submit:
        # Match features
        input_df = pd.DataFrame(0, index=[0], columns=model_columns)
        input_df['tenure'] = tenure
        input_df['MonthlyCharges'] = monthly
        input_df['TotalCharges'] = total
        
        if f"Contract_{contract}" in model_columns:
            input_df[f"Contract_{contract}"] = 1
            
        prob = model.predict_proba(input_df)[0][1]
        st.write(f"### Churn Probability: {prob:.1%}")