"""
Configuration settings for the Churn Prediction project
"""
from pathlib import Path
from typing import List

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# Dataset configuration
DATASET_NAME = "telecom_churn"
TEST_SIZE = 0.2
RANDOM_STATE = 42
STRATIFY_BY = "Churn"

# Feature configuration
CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_FEATURES: List[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

# Model configuration
MODELS_TO_TRAIN = ["logistic_regression", "xgboost", "random_forest"]

# Metrics thresholds
MIN_ROC_AUC = 0.75
MIN_F1_SCORE = 0.5

# API configuration
API_HOST = "0.0.0.0"
API_PORT = 8000
API_TITLE = "Customer Churn Prediction API"
API_VERSION = "1.0.0"

# Streamlit configuration
STREAMLIT_THEME = "light"

# Model parameters
MODEL_PARAMS = {
    "logistic_regression": {
        "random_state": RANDOM_STATE,
        "max_iter": 1000,
        "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
}

# SHAP configuration
SHAP_MAX_SAMPLES = 100  # For faster SHAP calculation

# Feature scaling
SCALE_NUMERIC_FEATURES = True
