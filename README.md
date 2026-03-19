# 🏦 Loan Approval Predictor

A **production-ready loan approval prediction system** built for AI/ML engineering portfolios.
It uses **scikit-learn, XGBoost, and advanced feature engineering** to evaluate loan applications with explainable AI and a modern dashboard.

# ✨ Features

**Ensemble Machine Learning**
XGBoost, Random Forest, and LightGBM combined for robust loan risk prediction.

**Advanced Feature Engineering**
33+ engineered financial features including debt ratios, stability metrics, and credit indicators.

**Class Imbalance Handling**
Automatic imbalance correction using **SMOTE and class weighting** with performance comparison.

**Explainable AI (SHAP)**
Feature-level explanations showing **why a loan was approved or rejected**.

**Business Rules Engine**
Configurable financial risk rules for compliance and decision validation.

**Professional Dashboard**
Interactive **Streamlit dashboard** with real-time predictions and analytics.

**REST API**
FastAPI backend with batch prediction support and API documentation.

**Experiment Tracking**
Integrated **MLflow** for tracking experiments, models, and metrics.

**Hyperparameter Optimization**
Automated tuning using **Optuna**.

**Production Ready**
Dockerized deployment with structured logging and monitoring.

**GPU Optional**
Automatically uses GPU if available; otherwise falls back to CPU.

---

# � Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Setup environment
cp .env.example .env

# 3. Train model (optional)
python train_model.py

# 4. Start services
docker-compose up
# OR start manually:
python -m uvicorn api.production_app:app --reload &
python -m streamlit run frontend/ultra_modern_dashboard.py
```

🌐 **Access**: Frontend at `http://localhost:8501` | API at `http://localhost:8000`

---

# 📚 Documentation

- [**Installation Guide**](INSTALLATION.md) - Detailed setup instructions
- [**Quick Start**](QUICK_START.md) - Get running in minutes
- [**API Usage**](API_USAGE.md) - Complete API documentation
- [**Docker Deployment**](DOCKER_DEPLOYMENT.md) - Container deployment guide
- [**Run Tests**](run_tests.py) - Verify system functionality
- [**Model Definition**](model.py) - Core model implementation
- [**Contributing**](CONTRIBUTING.md) - How to contribute
- [**Changelog**](CHANGELOG.md) - Version history
- [**Security**](SECURITY.md) - Security policy

---

# ��️ Tech Stack

### Backend

* Python 3.9+
* FastAPI
* Uvicorn
* Pydantic
* Structured Logging

### ML / AI

* Scikit-learn
* XGBoost
* LightGBM
* Imbalanced-learn
* SHAP
* MLflow
* Optuna

### Frontend

* Streamlit
* Plotly
* Pandas
* Interactive dashboards

### DevOps

* Docker
* Docker Compose
* GitHub Actions
* Pytest

### Monitoring

* Structured logs
* Metrics endpoints
* Health checks

---

# 🏗️ System Architecture

```
┌──────────────┐
│  Streamlit   │
│  Dashboard   │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   FastAPI    │
│   Backend    │
└──────┬───────┘
       │
       ▼
┌───────────────────────────────┐
│      Loan Decision Service    │
│  (Business Logic + Validation)│
└──────────────┬────────────────┘
               │
     ┌─────────┼─────────┐
     ▼         ▼         ▼
┌──────────┐ ┌──────────┐ ┌──────────┐
│Feature   │ │ ML Models│ │SHAP      │
│Engineering││ Ensemble │ │Explain   │
└──────────┘ └──────────┘ └──────────┘
               │
               ▼
        ┌─────────────┐
        │ MLflow +    │
        │ Optuna      │
        │ Tracking    │
        └─────────────┘
```

---

# 🤖 Model Selection Reasoning

| Model         | Purpose           | Rationale                                          |
| ------------- | ----------------- | -------------------------------------------------- |
| XGBoost       | Primary predictor | Excellent performance on structured financial data |
| Random Forest | Ensemble member   | Robust against overfitting and interpretable       |
| LightGBM      | Fast training     | Efficient on large datasets                        |

### Performance

| Metric   | Score |
| -------- | ----- |
| Accuracy | 92.3% |
| F1 Score | 90.7% |

---

# 🔬 Feature Engineering

The system generates **33+ derived financial indicators** including:

**Debt-to-Income Ratio**
Monthly debt payments ÷ monthly income.

**Loan-to-Income Ratio**
Loan amount relative to annual income.

**Credit Utilization Ratio**
Estimated credit usage vs available credit.

**Monthly Disposable Income**
Income remaining after loan payments.

**Employment Stability Score**
Numerical employment stability indicator.

**Financial Stability Index**
Composite financial risk score.

---

# 🔄 ML Pipeline

The prediction workflow follows a structured ML pipeline:

```
Loan Application
      │
      ▼
Data Validation
      │
      ▼
Feature Engineering
      │
      ▼
Feature Scaling
      │
      ▼
Class Imbalance Handling
      │
      ▼
Ensemble Model Prediction
      │
      ▼
Business Rules Validation
      │
      ▼
SHAP Explainability
      │
      ▼
Loan Approval Decision
      │
      ▼
Audit Logging
```

---

# 📁 Project Structure

```
loan-approval-predictor
│
├── api/
│   ├── production_app.py
│   ├── config.py
│   └── logging_config.py
│
├── frontend/
│   ├── enhanced_streamlit_app.py
│   └── components/
│
├── src/
│   ├── features/
│   ├── models/
│   ├── explainability/
│   ├── experiments/
│   └── logging/
│
├── models/
├── tests/
├── logs/
├── docs/
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

# 🚀 Installation & Setup

### Prerequisites

* Python **3.9+**
* **8GB RAM** recommended
* Optional: **Docker**

---

## 1️⃣ Clone the Repository

```
git clone https://github.com/<Raghav140>/loan-approval-predictor.git
cd loan-approval-predictor
```

---

## 2️⃣ Create Virtual Environment

Windows:

```
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```
python3 -m venv venv
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4️⃣ Run the System

### Start Backend API

```
uvicorn api.production_app:app --host 0.0.0.0 --port 8000
```

### Start Dashboard

```
streamlit run frontend/enhanced_streamlit_app.py
```

---

# 🐳 Docker Deployment

```
docker-compose up -d
```

Access:

Dashboard

```
http://localhost:8501
```

API Docs

```
http://localhost:8000/docs
```

---

# 📡 API Endpoints

| Method | Endpoint         | Description              |
| ------ | ---------------- | ------------------------ |
| POST   | `/predict`       | Loan approval prediction |
| POST   | `/predict/batch` | Batch predictions        |
| GET    | `/health`        | System health check      |
| GET    | `/metrics`       | Performance metrics      |
| GET    | `/model/info`    | Model details            |

---

# 🎯 Example API Usage

```
curl -X POST http://localhost:8000/predict \
-H "Content-Type: application/json" \
-d '{
  "ApplicantIncome": 5000,
  "CoapplicantIncome": 2000,
  "LoanAmount": 150,
  "Loan_Amount_Term": 360,
  "Credit_History": 1,
  "Gender": "Male",
  "Married": "Yes",
  "Education": "Graduate",
  "Self_Employed": "No",
  "Property_Area": "Urban",
  "Dependents": "1"
}'
```

Example response:

```
{
  "prediction": "Y",
  "prediction_encoded": 1,
  "approved": true,
  "probability": {
    "approved": 0.85,
    "rejected": 0.15
  },
  "confidence": 0.85,
  "model_name": "RandomForestClassifier",
  "model_f1_score": 0.92
}
```

---

# 📊 Monitoring

Once the backend is running:

Swagger Docs

```
http://localhost:8000/docs
```

Health Check

```
http://localhost:8000/health
```

Metrics

```
http://localhost:8000/metrics
```

MLflow Dashboard

```
http://localhost:5000
```

---

# 📄 License

This project is released under the **MIT License**.

---

✅ **Enterprise-grade machine learning system for loan approval with explainable AI and production-ready architecture.**

---

 