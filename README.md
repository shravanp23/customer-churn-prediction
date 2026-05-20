# 🔮 Customer Churn Prediction System

> A machine learning system that predicts which telecom customers are likely to leave — and recommends actions to retain them before it's too late.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green)
![AWS EC2](https://img.shields.io/badge/AWS-EC2-orange)
![AWS S3](https://img.shields.io/badge/AWS-S3-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-red)

---

## 🎯 Problem Statement

Telecom companies lose significant revenue when customers cancel subscriptions without warning. 
Acquiring a new customer costs 5x more than retaining an existing one.

This system predicts churn probability for each customer and recommends a specific retention 
action — enabling businesses to act before the customer leaves.

---

## 🏗️ Architecture

```
User → S3 Frontend → EC2 FastAPI → Random Forest Model → Prediction + Recommendation
```
┌─────────────────┐         ┌──────────────────┐        ┌─────────────────────┐
│   AWS S3        │  POST   │   AWS EC2         │  →     │  Random Forest      │
│   index.html    │ ──────► │   FastAPI :8000   │        │  Model (.pkl)       │
│   (Frontend)    │         │   /predict        │  ←     │  82% Accuracy       │
└─────────────────┘         └──────────────────┘        └─────────────────────┘

**AWS Services Used:**
- **EC2** (t2.micro, Ubuntu 24.04) — Hosts the FastAPI backend
- **S3** — Hosts the HTML frontend as a static website
- **Security Groups** — Controls inbound access on port 8000
- **IAM** — Manages access permissions

---

## 📊 Dataset

| Property | Details |
|---|---|
| Source | IBM Telco Customer Churn (Kaggle) |
| Records | 7,043 customers |
| Features | 20 (tenure, charges, contract type, services, etc.) |
| Target | Churn (Yes / No) |
| Class Split | 73% No Churn / 27% Churn |

**Download:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## 🤖 ML Pipeline

### 1. Data Preprocessing
- Dropped `customerID` (non-predictive identifier)
- Converted `TotalCharges` from string to numeric
- Encoded binary columns (Yes/No) as 1/0
- Applied Label Encoding to categorical columns
- Saved encoders as `.pkl` for reuse in API

### 2. Model Training
- Algorithm: **Random Forest Classifier**
- Train/Test Split: 80% / 20%
- Random State: 42

### 3. Model Evaluation

| Metric | Score |
|---|---|
| Accuracy | ~82% |
| Precision | ~84% |
| Recall | ~79% |
| F1 Score | ~81% |

> **Note:** Recall was prioritized over Accuracy — missing a churning customer 
> (false negative) is more costly than a false alarm (false positive).

### 4. Feature Importance (Top 5)
1. `tenure` — How long the customer has been with the company
2. `MonthlyCharges` — Higher charges = higher churn risk
3. `TotalCharges` — Correlated with tenure
4. `Contract` — Month-to-month customers churn far more
5. `InternetService` — Fiber optic customers churn more

---

## ⚡ API Reference

**Base URL:** `http://13.60.58.159:8000`

### GET /
Health check
```json
{"message": "Churn Prediction API is running!"}
```

### POST /predict
Predict churn for a customer.

**Request Body:**
```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.0,
  "TotalCharges": 170.0
}
```

**Response:**
```json
{
  "churn_prediction": true,
  "churn_probability": 81.3,
  "risk_level": "HIGH RISK",
  "recommendation": "Immediately offer a discount or loyalty reward. Assign retention team."
}
```

**Risk Levels:**
| Probability | Risk Level | Action |
|---|---|---|
| 0–39% | LOW RISK | No action needed |
| 40–69% | MEDIUM RISK | Send personalized offer |
| 70–100% | HIGH RISK | Assign retention team immediately |

---

## 🖥️ Tech Stack

| Layer | Technology |
|---|---|
| ML Model | scikit-learn (Random Forest) |
| Data Processing | pandas, numpy |
| API Framework | FastAPI + Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Cloud Compute | AWS EC2 (t2.micro) |
| Cloud Storage | AWS S3 (Static Hosting) |
| Model Serialization | pickle |
| Version Control | Git + GitHub |

---

## 🚀 Run Locally

**1. Clone the repo:**
```bash
git clone https://github.com/shravanp23/customer-churn-prediction.git
cd customer-churn-prediction
```

**2. Create virtual environment:**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies:**
```bash
pip install pandas numpy scikit-learn fastapi uvicorn
```

**4. Run the API:**
```bash
cd app
uvicorn app:app --reload
```

**5. Open the frontend:**
Open `app/index.html` in your browser. Make sure the fetch URL points to `http://localhost:8000`.

**6. Test the API docs:**
http://localhost:8000/docs

---

## 📁 Project Structure
customer-churn-prediction/
│
├── app/
│   ├── app.py                  ← FastAPI backend
│   ├── index.html              ← Frontend UI
│   ├── churn_model.pkl         ← Trained Random Forest model
│   ├── label_encoders.pkl      ← Saved encoders for categorical columns
│   └── feature_names.pkl       ← Feature order for prediction
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebook/
│   └── churn_model.ipynb       ← EDA + Training notebook
│
└── README.md

---

## 💼 Business Impact

> If the model identifies 100 at-risk customers per month and the retention 
> team successfully retains 30% of them at an average revenue of ₹700/month:
100 customers × 30% retention × ₹700/month = ₹21,000/month saved
= ₹2.52 lakh/year saved

This runs **automatically** — no manual analysis needed.

---

## 🔮 Future Improvements

- [ ] Add model retraining pipeline (weekly on fresh data)
- [ ] Implement MLflow for model versioning and experiment tracking
- [ ] Add data drift monitoring dashboard
- [ ] Containerize with Docker for easier deployment
- [ ] Migrate to AWS SageMaker endpoint for auto-scaling
- [ ] Add authentication to the API (JWT tokens)
- [ ] A/B test different retention strategies

---

## 👨‍💻 Author

**Shravan P**
- GitHub: [@shravanp23](https://github.com/shravanp23)
- Project built as part of placement preparation — YCCE 2027 Batch

---

## 📄 License

MIT License — feel free to use this project for learning.
