# app.py
import streamlit as st
import pandas as pd
import joblib
from src.preprocess import preprocess

# Load model and scaler
model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")
st.title("❤️ Heart Disease Prediction App")
st.markdown("Enter patient information below to predict the risk of heart disease.")

# --- User Input ---
def user_input_features():
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
    bp = st.number_input("Blood Pressure (BP)", min_value=50, max_value=250, value=120)
    cholesterol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("FBS over 120?", ["Yes", "No"])
    ekg = st.selectbox("EKG Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Max Heart Rate", min_value=50, max_value=250, value=150)
    exercise_angina = st.selectbox("Exercise Angina", ["Yes", "No"])
    st_depression = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope_st = st.selectbox("Slope of ST Segment", ["Upsloping", "Flat", "Downsloping"])
    vessels_fluro = st.number_input("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0)
    thallium = st.selectbox("Thallium Test Result", ["Normal", "Fixed Defect", "Reversible Defect"])
    
    data = {
        'Age': age,
        'Sex': sex,
        'Chest pain type': chest_pain,
        'BP': bp,
        'Cholesterol': cholesterol,
        'FBS over 120': fbs,
        'EKG results': ekg,
        'Max HR': max_hr,
        'Exercise angina': exercise_angina,
        'ST depression': st_depression,
        'Slope of ST': slope_st,
        'Number of vessels fluro': vessels_fluro,
        'Thallium': thallium
    }
    
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# --- Preprocess user input ---
input_processed, _ = preprocess(input_df, scaler=scaler, fit_scaler=False)

# --- Prediction ---
if st.button("Predict Heart Disease"):
    prediction = model.predict(input_processed)
    prediction_prob = model.predict_proba(input_processed)

    if prediction[0] == 1:
        st.error(f"The patient is likely to have heart disease. (Probability: {prediction_prob[0][1]*100:.2f}%)")
    else:
        st.success(f"The patient is unlikely to have heart disease. (Probability: {prediction_prob[0][0]*100:.2f}%)")