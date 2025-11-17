import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import threading
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import streamlit as st
import requests
import time

# ----------------------------
# Model Training
# ----------------------------
def train_model():
    try:
        model = joblib.load("diabetes_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler
    except:
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        columns = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
        ]
        df = pd.read_csv(url, names=columns)
        df["Weight"] = df["BMI"] * (1.75 ** 2)

        X = df[["Pregnancies", "Glucose", "BloodPressure", "Insulin", "BMI", "Age", "Weight"]]
        y = df["Outcome"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)

        joblib.dump(model, "diabetes_model.pkl")
        joblib.dump(scaler, "scaler.pkl")

        return model, scaler

model, scaler = train_model()

# ----------------------------
# Backend - FastAPI
# ----------------------------
app = FastAPI(title="Diabetes Prediction API")

class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    Insulin: float
    BMI: float
    Age: int
    Weight: float
    Gender: str

@app.post("/predict")
def predict(data: DiabetesInput):
    df = pd.DataFrame([{k: v for k, v in data.dict().items() if k not in ["Gender"]}])
    df_scaled = scaler.transform(df)
    prediction = model.predict(df_scaled)
    probability = model.predict_proba(df_scaled)[0][1]
    return {"prediction": int(prediction[0]), "probability": float(probability)}

def run_backend():
    uvicorn.run(app, host="127.0.0.1", port=8000)

# ----------------------------
# Frontend - Streamlit
# ----------------------------
def run_frontend():
    st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="wide")

    st.markdown("""
        <h1 style='text-align: center;'>🩺 Diabetes Prediction Application</h1>
        <p style='text-align: center;'>Enter the Your details to check diabetes risk:</p>
    """, unsafe_allow_html=True)

    left, center, right = st.columns([1, 2, 1])
    with center:
        st.header("Personal Info")
        Gender = st.selectbox("Gender", ["Male", "Female"])
        Pregnancies = st.text_input("Pregnancies", "")
        Age = st.text_input("Age", "")

        st.header("Vital Signs")
        Glucose = st.text_input("Glucose (mg/dL)", "")
        BloodPressure = st.text_input("Blood Pressure (mm Hg)", "")
        BMI = st.text_input("BMI (kg/m²)", "")
        Weight = st.text_input("Weight (kg)", "")

        if st.button("🔍 Predict"):
            try:
                input_data = {
                    "Pregnancies": int(Pregnancies),
                    "Glucose": float(Glucose),
                    "BloodPressure": float(BloodPressure),
                    "Insulin": 79.0,
                    "BMI": float(BMI),
                    "Age": int(Age),
                    "Weight": float(Weight),
                    "Gender": Gender
                }
            except:
                st.error("❌ Please ensure all inputs are numeric.")
                return

            if all(x in [0, 0.0] for x in input_data.values() if isinstance(x, (int, float))):
                st.warning("⚠️ Please enter at least one non-zero value to make a prediction.")
                return

            try:
                response = requests.post("http://127.0.0.1:8000/predict", json=input_data)
                result = response.json()

                if "prediction" not in result:
                    st.error("❌ Backend response error.")
                    return

                prediction = result["prediction"]
                probability = result["probability"]

                if prediction == 1:
                    st.markdown(f"""
                        <div style='text-align:center;'>
                            <h2 style='color:#c0392b;'>🔴 You have the diabetes</h2>
                            <p style='font-size:18px;'>Probability: <strong>{probability:.2f}</strong></p>
                        </div>
                    """, unsafe_allow_html=True)
                    st.markdown("""
                        ### 🩺 Recommendations:
                        - See a doctor for confirmatory tests.
                        - Adopt a low-sugar, high-fiber diet.
                        - Exercise 30–60 minutes daily.
                        - Monitor blood glucose regularly.
                        - Avoid smoking and manage stress.

                        ---
                        <div style='text-align:center; font-size:18px;'>
                        📞 <strong>TIP:</strong><br>
                        Please consult your healthcare provider for further tests and a treatment plan tailored to your needs.
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div style='text-align:center;'>
                            <h2 style='color:#27ae60;'>🟢 Not a diabetes</h2>
                            <p style='font-size:18px;'>Probability of diabetes: <strong>{probability:.2f}</strong></p>
                        </div>
                    """, unsafe_allow_html=True)
                    st.markdown("""
                        ### 💡 Prevention Tips:
                        - Maintain a balanced diet and healthy weight.
                        - Stay physically active and hydrated.
                        - Get regular screenings if at risk.
                        - Avoid sugary snacks and drinks.

                        ---
                        <div style='text-align:center; font-size:18px;'>
                        ✅ <strong>Call to Action:</strong><br>
                        Keep up the healthy habits! Consider regular screenings to stay ahead.
                        </div>
                    """, unsafe_allow_html=True)
            except Exception as e:
                st.warning(f"⚠️ Could not connect to backend: {e}")

# ----------------------------
# Run Backend & Frontend
# ----------------------------
if __name__ == "__main__":
    backend_thread = threading.Thread(target=run_backend, daemon=True)
    backend_thread.start()
    time.sleep(2)
    run_frontend()




