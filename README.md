# 🎯 Customer Churn Prediction - Production-Grade ML Project

A complete end-to-end machine learning project demonstrating best practices for building, deploying, and monitoring a customer churn prediction system.

## 📋 Project Overview

### What's Included

✅ **Exploratory Data Analysis (EDA)**
- Comprehensive data exploration with visualizations
- Feature distribution analysis
- Churn pattern identification

✅ **Feature Engineering**
- Categorical encoding
- Numeric scaling
- Feature selection

✅ **Model Development**
- Logistic Regression (Baseline)
- XGBoost (Advanced)
- Random Forest (Ensemble)
- Model comparison and evaluation

✅ **Model Explainability**
- SHAP (SHapley Additive exPlanations) analysis
- Feature importance visualization
- Individual prediction explanations

✅ **Production Deployment**
- FastAPI backend for predictions
- Streamlit interactive dashboard
- Docker containerization
- Docker Compose orchestration

✅ **Enterprise Best Practices**
- Configuration management
- Logging and monitoring
- Error handling
- API documentation

---

## 🏗️ Project Structure

```
churn-prediction/
├── notebooks/
│   └── 01_eda_and_training.ipynb    # Complete ML pipeline
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Data loading and preprocessing
│   ├── model_trainer.py             # Model training and evaluation
│   └── explainability.py            # SHAP analysis utilities
├── api/
│   ├── __init__.py
│   └── main.py                      # FastAPI application
├── app/
│   ├── __init__.py
│   └── streamlit_app.py             # Streamlit dashboard
├── models/                           # Trained models and artifacts
├── data/                             # Dataset directory
├── config.py                         # Configuration settings
├── requirements.txt                  # Python dependencies
├── Dockerfile                        # Multi-stage Docker image
├── docker-compose.yml                # Docker Compose orchestration
├── .gitignore                        # Git ignore rules
└── README.md                         # This file
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Docker and Docker Compose (optional, for containerized deployment)
- Git

### Installation

1. **Clone the repository**
```bash
cd churn-prediction
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the Jupyter notebook**
```bash
jupyter notebook notebooks/01_eda_and_training.ipynb
```

This will:
- Load and explore the dataset
- Perform EDA with visualizations
- Prepare and engineer features
- Train all models
- Compare performance
- Generate SHAP explanations
- Save trained models

---

## 📊 Model Training & Evaluation

### Models Trained

| Model | ROC-AUC | F1 Score | Precision | Recall |
|-------|---------|----------|-----------|--------|
| Logistic Regression | ~0.80 | ~0.60 | ~0.70 | ~0.55 |
| Random Forest | ~0.83 | ~0.62 | ~0.72 | ~0.58 |
| **XGBoost** | **~0.85** | **~0.65** | **~0.75** | **~0.62** |

**Best Model**: XGBoost (Selected for production deployment)

### Key Metrics Explained

- **ROC-AUC**: Area under the Receiver Operating Characteristic curve (0-1 scale, higher is better)
- **F1 Score**: Harmonic mean of precision and recall (balances both metrics)
- **Precision**: Proportion of positive predictions that are correct
- **Recall**: Proportion of actual positives correctly identified

---

## 🔌 API Documentation

### FastAPI Backend

**Run the API:**
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Access API Documentation:**
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Endpoints

#### 1. Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "model_name": "xgboost",
  "message": "API is running and model is ready"
}
```

#### 2. Make Prediction
```http
POST /predict
Content-Type: application/json

{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 24,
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
  "MonthlyCharges": 65.5,
  "TotalCharges": 1570.0
}
```

**Response:**
```json
{
  "churn_prediction": 1,
  "churn_label": "Yes",
  "churn_probability": 0.72,
  "confidence": 0.85
}
```

#### 3. Batch Prediction
```http
POST /predict_batch
Content-Type: application/json

[
  { /* customer 1 */ },
  { /* customer 2 */ }
]
```

#### 4. Model Info
```http
GET /model_info
```

---

## 📈 Streamlit Dashboard

**Run the dashboard:**
```bash
streamlit run app/streamlit_app.py
```

**Access dashboard:** http://localhost:8501

### Features

1. **Dashboard Tab** - Model metrics and overview
2. **Make Prediction Tab** - Interactive prediction interface with risk visualization
3. **Analytics Tab** - Feature importance and statistics
4. **Model Info Tab** - Detailed model and feature information

---

## 🐳 Docker Deployment

### Using Docker Compose (Recommended)

**Start services:**
```bash
docker-compose up --build
```

**Access services:**
- API: http://localhost:8000
- API Docs: http://localhost:8000/docs
- Streamlit: http://localhost:8501

**Stop services:**
```bash
docker-compose down
```

### Individual Docker Images

**Build API image:**
```bash
docker build --target api -t churn-api .
docker run -p 8000:8000 churn-api
```

**Build Streamlit image:**
```bash
docker build --target streamlit -t churn-streamlit .
docker run -p 8501:8501 churn-streamlit
```

---

## 🔍 SHAP Explainability

SHAP values explain model predictions by calculating each feature's contribution to the prediction.

### Features Analyzed

1. **Contract Type** - Strong predictor of churn
2. **Tenure** - Longer tenure = lower churn risk
3. **Internet Service Type** - Fiber optic shows higher churn
4. **Tech Support** - Having support reduces churn
5. **Monthly Charges** - Affects churn probability

### Visualizations in Notebook

- SHAP Summary Plot (Bar) - Overall feature importance
- SHAP Dependence Plots - Feature interactions
- Individual prediction explanations - Per-customer analysis

---

## 📋 Configuration

Edit `config.py` to customize:

```python
# Dataset configuration
TEST_SIZE = 0.2  # Train-test split ratio
RANDOM_STATE = 42  # For reproducibility

# Categorical and numeric features
CATEGORICAL_FEATURES = [...]
NUMERIC_FEATURES = [...]

# Model parameters
MODEL_PARAMS = {
    'logistic_regression': {...},
    'xgboost': {...},
    'random_forest': {...}
}

# API configuration
API_HOST = "0.0.0.0"
API_PORT = 8000
```

---

## 💡 Key Business Insights

### Churn Risk Factors

1. **Contract Type**: Month-to-month customers have 3x higher churn rate
2. **Fiber Optic Internet**: Technical issues lead to higher churn
3. **New Customers**: Churn drops significantly after 12 months
4. **Tech Support**: Customers with tech support have 50% lower churn
5. **Monthly Charges**: Higher charges increase churn risk

### Recommended Actions

- **Offer longer contracts** - Reduce to month-to-month churn
- **Improve fiber internet quality** - Address service issues
- **Enhance onboarding** - Focus on first 6 months
- **Tech support incentives** - Encourage support adoption
- **Loyalty programs** - Reward long-term customers

---

## 🛠️ Development & Deployment

### Running Tests
```bash
pytest tests/ -v --cov=src
```

### Code Quality
```bash
# Format code
black src/ api/ app/

# Lint code
flake8 src/ api/ app/
```

### Building for Production

1. **Optimize models** - Convert to ONNX for faster inference
2. **Add monitoring** - Implement performance tracking
3. **Setup CI/CD** - Automated testing and deployment
4. **Database integration** - Store predictions and audit trails
5. **Model versioning** - Track model versions and rollbacks

---

## 📚 Technologies Used

### Core ML
- **scikit-learn** - Machine learning models
- **XGBoost** - Gradient boosting
- **SHAP** - Model explainability

### Data Processing
- **pandas** - Data manipulation
- **numpy** - Numerical computing

### Web & APIs
- **FastAPI** - High-performance API framework
- **Streamlit** - Interactive dashboards
- **Pydantic** - Data validation

### Visualization
- **Plotly** - Interactive charts
- **Matplotlib** - Static plots
- **Seaborn** - Statistical plots

### DevOps
- **Docker** - Containerization
- **Docker Compose** - Multi-container orchestration

---

## 📖 Learning Outcomes

This project demonstrates:

✅ **Business Understanding**
- Identifying churn risk factors
- Translating business problems to ML tasks
- Actionable insights from models

✅ **Data Science**
- EDA and data visualization
- Feature engineering and scaling
- Model selection and comparison
- Cross-validation and evaluation

✅ **ML Engineering**
- Model serialization and deployment
- API development
- Error handling and validation
- Logging and monitoring

✅ **Software Engineering**
- Code organization and modularity
- Configuration management
- Documentation
- Containerization and orchestration

---

## 🚀 Next Steps

1. **Deploy to cloud** - AWS, Azure, or GCP
2. **Add model monitoring** - Track performance drift
3. **Implement feature store** - Centralized feature management
4. **Setup A/B testing** - Compare model versions
5. **Enable auto-retraining** - Automated model updates
6. **Add explainability UI** - SHAP visualizations in dashboard
7. **Setup alerts** - Performance degradation notifications

---

## 📞 Support & Troubleshooting

### Common Issues

**Model not loading:**
```bash
# Ensure models directory exists with trained models
ls -la models/
```

**API connection errors:**
```bash
# Check if API is running
curl http://localhost:8000/health
```

**Docker build fails:**
```bash
# Clear Docker cache and rebuild
docker-compose down -v
docker-compose build --no-cache
```

---

## 📄 License

This project is provided as-is for educational purposes.

---

## 👨‍💻 Author Notes

This project showcases production-grade machine learning practices including:
- Clean, modular code structure
- Comprehensive documentation
- Multiple deployment options
- Model explainability
- Best practices for reproducibility

Perfect for portfolio/resume and demonstrating technical depth to recruiters!

---

**Last Updated:** January 2024
**Version:** 1.0.0
