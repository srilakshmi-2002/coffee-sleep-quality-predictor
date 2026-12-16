import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. Load the trained model and preprocessing tools ---
# These files should be in the same directory as app.py
try:
    model = joblib.load('random_forest_model.joblib')
    scaler = joblib.load('scaler.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
    feature_columns = joblib.load('feature_columns.joblib')
except FileNotFoundError:
    st.error("Error: Model or preprocessing files not found. Make sure 'random_forest_model.joblib', 'scaler.joblib', 'label_encoder.joblib', and 'feature_columns.joblib' are in the same directory.")
    st.stop() # Stop the app if files are missing

# --- 2. Define the prediction function ---
def predict_sleep_quality(
    Age: int,
    Gender: str,
    Country: str,
    Coffee_Intake: float,
    Caffeine_mg: float,
    Sleep_Hours: float,
    BMI: float,
    Heart_Rate: int,
    Stress_Level: str,
    Physical_Activity_Hours: float,
    Occupation: str,
    Smoking: str,
    Alcohol_Consumption: str
):
    # Create a DataFrame from the input
    input_data = pd.DataFrame([[
        Age, Gender, Country, Coffee_Intake, Caffeine_mg, Sleep_Hours, BMI,
        Heart_Rate, Stress_Level, Physical_Activity_Hours, Occupation, Smoking, Alcohol_Consumption
    ]], columns=[
        'Age', 'Gender', 'Country', 'Coffee_Intake', 'Caffeine_mg',
        'Sleep_Hours', 'BMI', 'Heart_Rate', 'Stress_Level',
        'Physical_Activity_Hours', 'Occupation', 'Smoking', 'Alcohol_Consumption'
    ])

    # Identify categorical columns (must match how you did it in training)
    categorical_cols = ['Gender', 'Country', 'Stress_Level', 'Occupation', 'Smoking', 'Alcohol_Consumption']

    # Apply One-Hot Encoding to the input data
    input_encoded = pd.get_dummies(input_data, columns=categorical_cols, drop_first=True)

    input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)

    # Scale the numerical features
    input_scaled = scaler.transform(input_aligned)

    # Make prediction
    prediction_encoded = model.predict(input_scaled)

    # Inverse transform the prediction to get the original label
    prediction_label = label_encoder.inverse_transform(prediction_encoded)

    return prediction_label[0]

# --- 3. Streamlit App Interface ---

st.set_page_config(page_title="Coffee & Sleep Quality Predictor", layout="centered")

st.title("☕ Coffee & Sleep Quality Predictor 😴")
st.markdown("Enter your details to predict your likely sleep quality based on coffee intake and lifestyle factors.")

# Input widgets
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", min_value=18, max_value=90, value=40, step=1)
        gender = st.radio("Gender", ["Male", "Female"])
        coffee_intake = st.slider("Coffee Intake (cups/day)", min_value=0.0, max_value=10.0, value=2.5, step=0.1)
        caffeine_mg = st.slider("Caffeine mg/day", min_value=0, max_value=800, value=250, step=10)
        bmi = st.slider("BMI", min_value=15.0, max_value=40.0, value=25.0, step=0.1)
        heart_rate = st.slider("Heart Rate (bpm)", min_value=50, max_value=110, value=70, step=1)
        smoking = st.radio("Smoking", ["No", "Yes"]) # Ensure order matches your dataset if drop_first depends on it

    with col2:
        country = st.selectbox("Country", ["Germany", "Brazil", "Spain", "USA", "UK", "Canada", "Australia", "France", "Japan", "India", "China", "Mexico", "Italy", "Netherlands", "Sweden", "Switzerland", "South Africa", "Egypt", "Argentina", "New Zealand"]) # IMPORTANT: Populate with your actual countries
        sleep_hours = st.slider("Sleep Hours/night", min_value=3.0, max_value=10.0, value=7.0, step=0.1)
        stress_level = st.radio("Stress Level", ["Low", "Medium", "High"])
        physical_activity_hours = st.slider("Physical Activity Hours/week", min_value=0.0, max_value=20.0, value=10.0, step=0.1)
        occupation = st.selectbox("Occupation", ["Office", "Service", "Student", "Other"]) # IMPORTANT: Populate with your actual occupations
        alcohol_consumption = st.radio("Alcohol Consumption", ["No", "Yes"]) # Ensure order matches your dataset if drop_first depends on it


    # Submit button
    submitted = st.form_submit_button("Predict Sleep Quality")

    if submitted:
        # Call the prediction function
        result = predict_sleep_quality(
            Age=age,
            Gender=gender,
            Country=country,
            Coffee_Intake=coffee_intake,
            Caffeine_mg=caffeine_mg,
            Sleep_Hours=sleep_hours,
            BMI=bmi,
            Heart_Rate=heart_rate,
            Stress_Level=stress_level,
            Physical_Activity_Hours=physical_activity_hours,
            Occupation=occupation,
            Smoking=smoking,
            Alcohol_Consumption=alcohol_consumption
        )
        st.success(f"Predicted Sleep Quality: **{result}**")

st.markdown("---")
st.markdown("This model uses a Random Forest Classifier trained on a synthetic Global Coffee Health Dataset.")
    