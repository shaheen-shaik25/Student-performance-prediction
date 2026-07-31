"""
app.py
------
Streamlit web app for the Student Performance Prediction project.

Run with:
    streamlit run app.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from predict import predict_score
from utils import ARTIFACTS_DIR

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Student Performance Prediction")
st.markdown(
    "Predict a student's expected **final exam score** based on demographic, "
    "social, and educational factors, and help identify students who may "
    "need additional support."
)

# ---- Sidebar: model info ----
with st.sidebar:
    st.header("ℹ️ About")
    best_model_path = ARTIFACTS_DIR / "best_model_name.txt"
    if best_model_path.exists():
        best_model_name = best_model_path.read_text().strip()
        st.markdown(f"**Deployed model:** {best_model_name}")

    comparison_path = ARTIFACTS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        st.markdown("**Model comparison (test set):**")
        comp_df = pd.read_csv(comparison_path, index_col=0)
        st.dataframe(comp_df.style.format("{:.3f}"))

    st.markdown("---")
    st.markdown(
        "Built with **Scikit-learn**, **XGBoost**, and **Streamlit**.\n\n"
        "Workflow: Data Cleaning → EDA → Feature Engineering → "
        "Train/Test Split → Model Training → Evaluation → Prediction."
    )

# ---- Input form ----
st.subheader("Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 15, 18, 16)
    study_time = st.selectbox(
        "Weekly Study Time Band",
        options=[1, 2, 3, 4],
        format_func=lambda x: {1: "<2 hrs", 2: "2-5 hrs", 3: "5-10 hrs", 4: ">10 hrs"}[x],
    )
    hours_studied = st.slider("Hours Studied per Week", 1.0, 40.0, 15.0, 0.5)
    attendance = st.slider("Attendance (%)", 40.0, 100.0, 85.0, 0.5)
    previous_grades = st.slider("Previous Grades (0-100)", 0.0, 100.0, 65.0, 0.5)
    sleep_hours = st.slider("Sleep Hours per Night", 3.0, 10.0, 7.0, 0.5)

with col2:
    tutoring_sessions = st.slider("Tutoring Sessions per Month", 0, 5, 1)
    parental_education = st.selectbox(
        "Parental Education", ["None", "High School", "Bachelor", "Master", "PhD"]
    )
    internet_access = st.selectbox("Internet Access", ["Yes", "No"])
    extra_activities = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    family_income = st.selectbox("Family Income Level", ["Low", "Medium", "High"])
    motivation_level = st.selectbox("Motivation Level", ["Low", "Medium", "High"])

st.markdown("---")

if st.button("🔮 Predict Final Score", use_container_width=True):
    input_dict = {
        "Gender": gender,
        "Age": age,
        "Study_Time": study_time,
        "Hours_Studied": hours_studied,
        "Attendance": attendance,
        "Previous_Grades": previous_grades,
        "Parental_Education": parental_education,
        "Internet_Access": internet_access,
        "Extra_Activities": extra_activities,
        "Sleep_Hours": sleep_hours,
        "Tutoring_Sessions": tutoring_sessions,
        "Family_Income": family_income,
        "Motivation_Level": motivation_level,
    }

    try:
        score = predict_score(input_dict)
        st.success(f"### Predicted Final Score: **{score} / 100**")

        if score >= 80:
            st.info("🌟 This student is performing excellently.")
        elif score >= 60:
            st.info("✅ This student is performing well but could improve.")
        elif score >= 40:
            st.warning("⚠️ This student may need additional academic support.")
        else:
            st.error("🚨 This student is at risk and needs immediate intervention.")

        st.progress(min(int(score), 100))

    except FileNotFoundError:
        st.error(
            "Model artifacts not found. Please run `python src/model_training.py` "
            "first to train and save the model."
        )

st.markdown("---")
st.caption(
    "Note: This app uses a model trained on synthetic data generated to mirror "
    "well-known student performance datasets. Retrain on real data "
    "(UCI / Kaggle Student Performance datasets) for production use."
)
