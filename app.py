import streamlit as st
import pandas as pd
import joblib

model = joblib.load("Decision_tree.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("Heart Stroke Prediction by Tanay")
st.markdown("Provide the following details to check your heart stroke risk:")

age = st.slider("Age", 18, 100, 40)
sex_text = st.selectbox("Sex", ["M", "F"])
sex = 1 if sex_text == "M" else 0
cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
resting_ecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise-Induced Angina (0=No, 1=Yes)", [0, 1])
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope (0=Up, 1=Flat, 2=Down)", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3], index=0)
thal = st.selectbox("Thal (1=Normal, 2=Fixed defect, 3=Reversible defect)", [1, 2, 3], index=0)

if st.button("Predict"):
    raw_input = {
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': resting_bp,
        'chol': cholesterol,
        'fbs': fasting_bs,
        'restecg': resting_ecg,
        'thalach': max_hr,
        'exang': exercise_angina,
        'oldpeak': oldpeak,
        'slope': st_slope,
        'ca': ca,
        'thal': thal
    }

    input_df = pd.DataFrame([raw_input])
    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(scaled_input)[0][1]
        st.write(f"Probability of heart disease: {prob:.2f}")

    if prediction == 1:
        st.error("High Risk of Heart Disease")
    else:
        st.success(" Low Risk of Heart Disease")
