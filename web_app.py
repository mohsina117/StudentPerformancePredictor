
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AI Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "models" / "best_model.pkl"
    )

model = load_model()

# Application title
st.title("AI Student Performance Predictor")
st.write(
    "Predict your academic performance using "
    "machine learning."
)

st.divider()

# Student information
course = st.text_input("Course Name (Optional)")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Student Information")

    age = st.number_input(
        "Age",
        min_value=15,
        max_value=50,
        value=20
    )

    studytime = st.selectbox(
        "Weekly Study Time",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Less than 2 hours",
            2: "2–5 hours",
            3: "5–10 hours",
            4: "More than 10 hours"
        }[x]
    )

    failures = st.number_input(
        "Previous Academic Failures",
        min_value=0,
        max_value=3,
        value=0
    )

    absences = st.number_input(
        "Number of Absences",
        min_value=0,
        max_value=93,
        value=0
    )

    health = st.selectbox(
        "Health Condition",
        options=[1, 2, 3, 4, 5],
        index=4,
        format_func=lambda x: {
            1: "Very Poor",
            2: "Poor",
            3: "Average",
            4: "Good",
            5: "Very Good"
        }[x]
    )

with col2:
    st.subheader("Academic Information")

    schoolsup = st.selectbox(
        "Additional Educational Support",
        ["No", "Yes"]
    )

    internet = st.selectbox(
        "Internet Access",
        ["Yes", "No"]
    )

    assessment1 = st.number_input(
        "Assessment 1 (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    assessment2 = st.number_input(
        "Assessment 2 (%)",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

st.divider()

# Prediction
if st.button(
    "Predict Academic Performance",
    type="primary",
    use_container_width=True
):

    student_data = pd.DataFrame([{
        "age": age,
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "schoolsup": 1 if schoolsup == "Yes" else 0,
        "internet": 1 if internet == "Yes" else 0,
        "health": health,
        "G1": assessment1 / 5,
        "G2": assessment2 / 5
    }])

    prediction = float(
        model.predict(student_data)[0]
    ) * 5

    prediction = max(0, min(100, prediction))

    # Performance classification
    if prediction >= 80:
        performance = "Excellent"
    elif prediction >= 70:
        performance = "Very Good"
    elif prediction >= 60:
        performance = "Good"
    elif prediction >= 50:
        performance = "Average"
    elif prediction >= 33:
        performance = "Below Average"
    else:
        performance = "Poor"

    # Academic risk
    if prediction < 33:
        risk = "High"
    elif prediction < 50:
        risk = "Moderate"
    else:
        risk = "Low"

    outcome = "Pass" if prediction >= 33 else "Fail"

    # Display results
    st.divider()
    st.header("Prediction Results")

    if course.strip():
        st.write(f"Course: {course}")

    r1, r2, r3, r4 = st.columns(4)

    r1.metric(
        "Predicted Score",
        f"{prediction:.2f}%"
    )

    r2.metric("Performance", performance)
    r3.metric("Predicted Outcome", outcome)
    r4.metric("Academic Risk", risk)

    st.progress(prediction / 100)

    if outcome == "Pass":
        st.success("Predicted outcome: Pass")
    else:
        st.error("Predicted outcome: Fail")

    # Personalized recommendations
    st.subheader("Personalized Recommendations")

    recommendations = []

    if studytime <= 2:
        recommendations.append(
            "Increase your weekly study time."
        )

    if absences > 5:
        recommendations.append(
            "Improve your class attendance."
        )

    if assessment1 < 60 or assessment2 < 60:
        recommendations.append(
            "Review weak academic topics and "
            "practice regularly."
        )

    if assessment2 < assessment1:
        recommendations.append(
            "Your recent academic performance has "
            "declined. Identify areas for improvement."
        )

    if failures > 0:
        recommendations.append(
            "Review previously difficult subjects "
            "and seek academic guidance."
        )

    if health <= 2:
        recommendations.append(
            "Prioritize your health and maintain "
            "a balanced study routine."
        )

    if schoolsup == "No" and prediction < 50:
        recommendations.append(
            "Consider seeking additional "
            "educational support."
        )

    if not recommendations:
        recommendations.append(
            "Maintain your current study habits "
            "and consistent academic performance."
        )

    for recommendation in recommendations:
        st.write(f"• {recommendation}")

# Footer
st.divider()

st.caption(
    "Machine Learning Model: Random Forest Regressor | "
    "Dataset: UCI Student Performance"
)

st.caption(
    "Educational demonstration only. The model was "
    "trained on Portuguese secondary-school data. "
    "Assessment inputs approximate previous grading "
    "periods. The 33% passing threshold is customized. "
    "Predictions may not accurately represent university "
    "students or ages outside the training range of 15–22."
)
