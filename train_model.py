import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="FitMat Health Predictor", page_icon="💙", layout="centered")

@st.cache_resource
def load_models():
    dt_model = joblib.load("decision_tree_model.pkl")
    rf_model = joblib.load("random_forest_model.pkl")
    return dt_model, rf_model

@st.cache_data
def load_dataset():
    return pd.read_csv("heart_rate_dataset (3).csv")

dt_model, rf_model = load_models()
df = load_dataset()

def calculate_bmi(weight: float, height_cm: float) -> float:
    height_m = height_cm / 100
    return weight / (height_m ** 2)

def get_bmi_status(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    return "Obese"

def get_heart_status(heartbeat: float) -> str:
    if heartbeat < 60:
        return "Low Heart Rate"
    elif heartbeat <= 100:
        return "Normal Heart Rate"
    return "High Heart Rate"

def get_temp_status(temp: float) -> str:
    if temp < 36.1:
        return "Low Temperature"
    elif temp <= 37.2:
        return "Normal Temperature"
    return "High Temperature"

def get_yoga_suggestion(final_result: str, bmi_status: str) -> str:
    result_text = str(final_result).lower()

    if "critical" in result_text:
        return "Avoid yoga for now and consult a doctor."
    elif "abnormal" in result_text:
        return "10 to 15 minutes of light yoga and breathing exercises."
    elif "normal" in result_text:
        if bmi_status == "Normal":
            return "30 minutes of regular yoga."
        elif bmi_status == "Overweight":
            return "20 to 25 minutes of light yoga with stretching."
        elif bmi_status == "Underweight":
            return "15 to 20 minutes of mild yoga and relaxation."
        else:
            return "20 minutes of guided yoga and breathing."
    return "Please recheck the input values."

def calculate_health_score(final_result: str, bmi_status: str, heartbeat: float, temp: float) -> int:
    score = 100

    result_text = str(final_result).lower()

    if "critical" in result_text:
        score -= 35
    elif "abnormal" in result_text:
        score -= 20
    elif "disagree" in result_text:
        score -= 15

    if bmi_status == "Underweight":
        score -= 10
    elif bmi_status == "Overweight":
        score -= 10
    elif bmi_status == "Obese":
        score -= 20

    if heartbeat < 60 or heartbeat > 100:
        score -= 15

    if temp < 36.1 or temp > 37.2:
        score -= 15

    if score < 0:
        score = 0

    return score

def get_health_score_status(score: int) -> str:
    if score >= 85:
        return "Excellent"
    elif score >= 70:
        return "Good"
    elif score >= 50:
        return "Average"
    return "Needs Attention"

st.title("💙 FitMat Health Predictor")
st.write("Enter your health details to get the prediction report.")

st.subheader("Enter Input Details")

age = st.number_input("Age", min_value=0, max_value=120, value=0, step=1)
height_cm = st.number_input("Height (cm)", min_value=0.0, max_value=250.0, value=0.0, step=0.1)
weight = st.number_input("Weight (kg)", min_value=0.0, max_value=300.0, value=0.0, step=0.1)
temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=45.0, value=0.0, step=0.1)
heartrate1 = st.number_input("Heartbeat (bpm)", min_value=0, max_value=250, value=0, step=1)

if st.button("Predict"):
    if age == 0 or height_cm == 0 or weight == 0 or temp == 0 or heartrate1 == 0:
        st.warning("Please enter all values before prediction.")
    else:
        try:
            new_data = pd.DataFrame({
                "age": [age],
                "weight": [weight],
                "temp": [temp],
                "heartrate1": [heartrate1]
            })

            dt_result = dt_model.predict(new_data)[0]
            rf_result = rf_model.predict(new_data)[0]

            if dt_result == rf_result:
                final_result = dt_result
            else:
                final_result = "Models disagree - prediction not confirmed"

            bmi = calculate_bmi(weight, height_cm)
            bmi_status = get_bmi_status(bmi)
            heart_status = get_heart_status(heartrate1)
            temp_status = get_temp_status(temp)
            yoga = get_yoga_suggestion(final_result, bmi_status)
            health_score = calculate_health_score(final_result, bmi_status, heartrate1, temp)
            health_score_status = get_health_score_status(health_score)

            st.success("Prediction completed successfully.")

            st.subheader("FitMat Health Report")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Input Details")
                st.write(f"**Age:** {age}")
                st.write(f"**Height:** {height_cm} cm")
                st.write(f"**Weight:** {weight} kg")
                st.write(f"**Temperature:** {temp} °C")
                st.write(f"**Heartbeat:** {heartrate1} bpm")

            with col2:
                st.markdown("### Health Status")
                st.write(f"**BMI:** {bmi:.2f}")
                st.write(f"**BMI Status:** {bmi_status}")
                st.write(f"**Heart Rate Status:** {heart_status}")
                st.write(f"**Temperature Status:** {temp_status}")

            st.markdown("### Algorithm Results")
            st.write(f"**Decision Tree:** {dt_result}")
            st.write(f"**Random Forest:** {rf_result}")
            st.write(f"**Final Result:** {final_result}")

            st.markdown("### Health Score")
            st.write(f"**Health Score:** {health_score} / 100")
            st.write(f"**Score Status:** {health_score_status}")

            st.markdown("### Yoga Suggestion")
            st.info(yoga)

            st.markdown("### Dataset Charts")

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.markdown("**Health Condition Count**")
                st.bar_chart(df["val"].value_counts())

                st.markdown("**Age Distribution**")
                st.bar_chart(df["age"].value_counts().sort_index())

            with chart_col2:
                st.markdown("**Temperature Distribution**")
                temp_counts = df["temp"].round(1).value_counts().sort_index()
                st.line_chart(temp_counts)

                st.markdown("**Heart Rate Distribution**")
                hr_counts = df["heartrate1"].value_counts().sort_index()
                st.line_chart(hr_counts)

        except Exception as e:
            st.error(f"Error: {e}")