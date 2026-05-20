from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np

# Load model and encoders
with open('churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('label_encoders.pkl', 'rb') as f:
    label_encoders = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

app = FastAPI(title="Customer Churn Prediction API")

# Allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def home():
    return {"message": "Churn Prediction API is running!"}

@app.post("/predict")
def predict(data: CustomerData):
    input_dict = data.dict()

    # Encode binary fields
    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
    for key in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        input_dict[key] = binary_map.get(input_dict[key], 0)
    input_dict['gender'] = binary_map.get(input_dict['gender'], 0)

    # Encode categorical fields using saved encoders
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity',
                'OnlineBackup', 'DeviceProtection', 'TechSupport',
                'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod']

    for col in cat_cols:
        if col in label_encoders:
            try:
                input_dict[col] = label_encoders[col].transform([input_dict[col]])[0]
            except:
                input_dict[col] = 0

    # Build feature array in correct order
    features = [input_dict[f] for f in feature_names]
    features_array = np.array(features).reshape(1, -1)

    # Predict
    prediction = model.predict(features_array)[0]
    probability = model.predict_proba(features_array)[0][1]
    churn_percent = round(probability * 100, 1)

    # Recommendation
    if churn_percent >= 70:
        risk = "HIGH RISK"
        recommendation = "Immediately offer a discount or loyalty reward. Assign retention team."
    elif churn_percent >= 40:
        risk = "MEDIUM RISK"
        recommendation = "Send a personalized email with a special offer or upgrade incentive."
    else:
        risk = "LOW RISK"
        recommendation = "Customer is satisfied. No immediate action needed."

    return {
        "churn_prediction": bool(prediction),
        "churn_probability": churn_percent,
        "risk_level": risk,
        "recommendation": recommendation
    }