import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import time

# ---------------- PATH ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'churn_model.pkl')
COLUMNS_PATH = os.path.join(BASE_DIR, 'models', 'model_columns.pkl')

# ---------------- LOAD ----------------
@st.cache_resource
def load_assets():
    if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
        return joblib.load(MODEL_PATH), joblib.load(COLUMNS_PATH)
    return None, None

model, model_columns = load_assets()

# ---------------- SESSION ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="Churn Predictor", layout="wide")

st.title("📊 Telecom Churn Intelligence System")
st.caption("AI-powered customer churn prediction dashboard")

if model is None:
    st.error("❌ Model not found. Run training first.")
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.header("📥 Customer Input")

tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12, help="Duration customer stayed")
monthly = st.sidebar.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total = st.sidebar.number_input("Total Charges", 0.0, 10000.0, 800.0)

contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet", ["DSL", "Fiber optic", "No"])

predict_btn = st.sidebar.button("🚀 Predict")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Insights", "ℹ️ About"])

# ================== PREDICTION ==================
with tab1:

    if predict_btn:

        with st.spinner("Analyzing customer behavior..."):
            time.sleep(1)

        input_df = pd.DataFrame(0, index=[0], columns=model_columns)
        input_df['tenure'] = tenure
        input_df['MonthlyCharges'] = monthly
        input_df['TotalCharges'] = total

        if f"Contract_{contract}" in input_df.columns:
            input_df[f"Contract_{contract}"] = 1

        if f"InternetService_{internet}" in input_df.columns:
            input_df[f"InternetService_{internet}"] = 1

        prob = model.predict_proba(input_df)[0][1]
        risk = "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"

        # Save history
        st.session_state.history.append({
            "Tenure": tenure,
            "Monthly": monthly,
            "Contract": contract,
            "Probability": prob
        })

        # KPI CARDS
        col1, col2, col3 = st.columns(3)
        col1.metric("Prediction", "Churn" if prob > 0.5 else "No Churn")
        col2.metric("Probability", f"{prob:.2%}")
        col3.metric("Risk Level", risk)

        # COLOR BAR
        color = "red" if risk == "High" else "orange" if risk == "Medium" else "green"
        st.markdown(f"<div style='height:10px;background:{color}'></div>", unsafe_allow_html=True)

        # PROGRESS
        st.progress(float(prob))

        # PIE CHART
        fig, ax = plt.subplots()
        ax.pie([prob, 1-prob], labels=["Churn", "Stay"], autopct='%1.1f%%')
        st.pyplot(fig)

        # RECOMMENDATIONS
        st.subheader("💡 Recommendations")
        if risk == "High":
            st.error("Offer discounts, upgrade plans, customer support follow-up")
        elif risk == "Medium":
            st.warning("Engage customer with loyalty programs")
        else:
            st.success("Customer is stable")

        # WHY PREDICTION
        st.subheader("🧠 Why this prediction?")
        st.write("Top influencing factors:")
        st.write("- Contract type")
        st.write("- Monthly charges")
        st.write("- Tenure")

        # DOWNLOAD CSV
        df_hist = pd.DataFrame(st.session_state.history)
        st.download_button("📥 Download History CSV", df_hist.to_csv(index=False), "history.csv")

# ================== INSIGHTS ==================
with tab2:

    st.subheader("📈 Feature Importance")

    try:
        importances = model.feature_importances_
        feat_df = pd.DataFrame({
            "Feature": model_columns,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).head(10)

        st.bar_chart(feat_df.set_index("Feature"))

    except:
        st.info("Feature importance not available")

    # HISTORY TABLE
    st.subheader("📜 Prediction History")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history))

        avg_prob = pd.DataFrame(st.session_state.history)["Probability"].mean()
        st.metric("Average Churn Risk", f"{avg_prob:.2%}")

# ================== ABOUT ==================
with tab3:

    st.subheader("ℹ️ Model Information")

    st.write("""
    - Model: XGBoost Classifier  
    - Task: Binary Classification  
    - Dataset: Telecom Customer Churn  
    - Status: ✅ Active  
    """)

    st.info("Future Enhancements: Add database, authentication, real-time tracking")

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("🚀 Built with Streamlit | Built by Sourabh Patil | Telecom Churn Machine Learning Project")