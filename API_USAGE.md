# 🤖 **API Usage Guide**

Complete guide for using the Loan Approval Predictor API.

## 🌐 **Base URL**

```
Development: http://localhost:8000
Production: https://your-domain.com
```

## 📋 **Authentication**

Currently no authentication required (add API keys for production).

## 🚀 **Endpoints**

### **1. Health Check**
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-03-19T18:30:00Z",
  "version": "2.0.0"
}
```

### **2. Make Prediction**
```http
POST /predict
```

**Request Body:**
```json
{
  "ApplicantIncome": 50000,
  "CoapplicantIncome": 0,
  "LoanAmount": 100,
  "Loan_Amount_Term": 360,
  "Credit_History": 1,
  "Property_Area": "Urban",
  "Married": "Yes",
  "Education": "Graduate",
  "Dependents": "0",
  "Gender": "Male",
  "Self_Employed": "No"
}
```

**Response:**
```json
{
  "prediction": "N",
  "prediction_encoded": 0,
  "approved": false,
  "probability": {
    "approved": 0.3,
    "rejected": 0.7
  },
  "confidence": 0.7,
  "model_name": "Hybrid (Random Forest + Risk Assessment)",
  "model_f1_score": 0.85,
  "processing_time": 0.05,
  "request_id": "req_123456",
  "timestamp": "2026-03-19T18:30:00Z"
}
```

### **3. Batch Prediction**
```http
POST /predict/batch
```

**Request Body:**
```json
{
  "applicants": [
    {
      "ApplicantIncome": 50000,
      "CoapplicantIncome": 0,
      "LoanAmount": 100,
      "Loan_Amount_Term": 360,
      "Credit_History": 1,
      "Property_Area": "Urban",
      "Married": "Yes",
      "Education": "Graduate",
      "Dependents": "0",
      "Gender": "Male",
      "Self_Employed": "No"
    }
  ]
}
```

### **4. Model Information**
```http
GET /model/info
```

**Response:**
```json
{
  "model_name": "Random Forest Classifier",
  "version": "2.0.0",
  "features": [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
    "Married",
    "Education",
    "Dependents",
    "Gender",
    "Self_Employed"
  ],
  "performance": {
    "accuracy": 0.85,
    "f1_score": 0.85,
    "precision": 0.82,
    "recall": 0.88
  }
}
```

## 📝 **Python Client Example**

```python
import requests
import json

# API endpoint
url = "http://localhost:8000/predict"

# Sample data
data = {
    "ApplicantIncome": 50000,
    "CoapplicantIncome": 0,
    "LoanAmount": 100,
    "Loan_Amount_Term": 360,
    "Credit_History": 1,
    "Property_Area": "Urban",
    "Married": "Yes",
    "Education": "Graduate",
    "Dependents": "0",
    "Gender": "Male",
    "Self_Employed": "No"
}

# Make request
response = requests.post(url, json=data)

# Handle response
if response.status_code == 200:
    result = response.json()
    print(f"Prediction: {result['prediction']}")
    print(f"Approved: {result['approved']}")
    print(f"Confidence: {result['confidence']:.2f}")
else:
    print(f"Error: {response.status_code}")
    print(response.text)
```

## 📝 **JavaScript Client Example**

```javascript
// API endpoint
const url = 'http://localhost:8000/predict';

// Sample data
const data = {
  ApplicantIncome: 50000,
  CoapplicantIncome: 0,
  LoanAmount: 100,
  Loan_Amount_Term: 360,
  Credit_History: 1,
  Property_Area: 'Urban',
  Married: 'Yes',
  Education: 'Graduate',
  Dependents: '0',
  Gender: 'Male',
  Self_Employed: 'No'
};

// Make request
fetch(url, {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify(data)
})
.then(response => response.json())
.then(result => {
  console.log('Prediction:', result.prediction);
  console.log('Approved:', result.approved);
  console.log('Confidence:', result.confidence);
})
.catch(error => console.error('Error:', error));
```

## 🔧 **cURL Examples**

```bash
# Health check
curl -X GET http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "ApplicantIncome": 50000,
    "CoapplicantIncome": 0,
    "LoanAmount": 100,
    "Loan_Amount_Term": 360,
    "Credit_History": 1,
    "Property_Area": "Urban",
    "Married": "Yes",
    "Education": "Graduate",
    "Dependents": "0",
    "Gender": "Male",
    "Self_Employed": "No"
  }'
```

## 📊 **Error Handling**

### **Common Error Responses**

**400 Bad Request**
```json
{
  "error": "Validation Error",
  "message": "Missing required field: ApplicantIncome",
  "timestamp": "2026-03-19T18:30:00Z"
}
```

**500 Internal Server Error**
```json
{
  "error": "Server Error",
  "message": "Model not loaded",
  "timestamp": "2026-03-19T18:30:00Z"
}
```

## 🚨 **Rate Limiting**

Currently no rate limiting (implement for production).

## 🔒 **Security Notes**

- Add API key authentication for production
- Implement HTTPS in production
- Add request validation and sanitization
- Consider rate limiting and IP whitelisting

## 📚 **Interactive Documentation**

Visit `http://localhost:8000/docs` for interactive API documentation.
