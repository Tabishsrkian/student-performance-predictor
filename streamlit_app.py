# streamlit_app.py

import streamlit as st
import joblib

st.title("🎓 Student Performance Predictor")

model = joblib.load("student_performance_model.pkl")

st.header("Enter Student Information")
grade = st.slider("Past Grades (40-100)", 40, 100, 75)
attendance = st.slider("Attendance (%)", 60, 100, 85)
engagement = st.slider("Engagement Score (0-1)", 0.0, 1.0, 0.7)
study_hours = st.slider("Study Hours Per Week", 5, 25, 15)
parent_edu = st.selectbox("Parent Education Level", ["High School", "Bachelor's", "Master's+"])
edu_map = {"High School": 0, "Bachelor's": 1, "Master's+": 2}
parent_level = edu_map[parent_edu]

if st.button("Predict Performance"):
    input_data = [[grade, attendance, engagement, study_hours, parent_level]]
    result = model.predict(input_data)[0]
    st.success(f"📈 Predicted Performance Score: {result:.2f}")
