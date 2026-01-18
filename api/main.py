"""
FastAPI application for customer churn prediction
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from config import API_TITLE, API_VERSION, API_HOST, API_PORT

# Initialize FastAPI app
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="Customer Churn Prediction API"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model paths - look in root models directory
MODELS_DIR = Path(__file__).parent.parent / "models"

# Load model, scaler, and metadata
try:
    model = joblib.load(MODELS_DIR / "xgboost.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    metadata = joblib.load(MODELS_DIR / "metadata.pkl")
    logger.info("✓ Model, scaler, and metadata loaded successfully")
except Exception as e:
    logger.error(f"Error loading model artifacts: {e}")
    model = None
    scaler = None
    metadata = None


# Pydantic models for request/response
class CustomerData(BaseModel):
    """Input data for churn prediction"""
    gender: str = Field(..., example="Male")
    SeniorCitizen: int = Field(..., ge=0, le=1, example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., ge=0, le=72, example=24)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="No")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., gt=0, example=65.5)
    TotalCharges: float = Field(..., ge=0, example=1570.0)

    class Config:
        schema_extra = {
            "example": {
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
                "TotalCharges": 1570.0,
            }
        }


class PredictionResponse(BaseModel):
    """Prediction response"""
    churn_prediction: int = Field(..., description="0: No Churn, 1: Churn")
    churn_label: str = Field(..., description="Prediction label: 'No' or 'Yes'")
    churn_probability: float = Field(..., description="Probability of churn (0-1)")
    confidence: float = Field(..., description="Confidence score")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_name: str
    message: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return HealthResponse(
        status="healthy",
        model_name=metadata.get("best_model", "unknown") if metadata else "unknown",
        message="API is running and model is ready"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(customer: CustomerData):
    """
    Predict customer churn
    
    Args:
        customer: Customer data
        
    Returns:
        Churn prediction with probability
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert to DataFrame
        customer_dict = customer.dict()
        df = pd.DataFrame([customer_dict])
        
        # Encode categorical features
        from sklearn.preprocessing import LabelEncoder
        
        categorical_features = metadata.get("categorical_features", [])
        numeric_features = metadata.get("numeric_features", [])
        
        # Encode categorical variables
        for col in categorical_features:
            if col in df.columns:
                le = LabelEncoder()
                # Fit on the training data categories (assuming they're in the model)
                df[col] = le.fit_transform(df[col].astype(str))
        
        # Scale numeric features
        if numeric_features and len(numeric_features) > 0:
            df[numeric_features] = scaler.transform(df[numeric_features])
        
        # Select only features used in training
        all_features = metadata.get("all_features", [])
        df = df[all_features]
        
        # Make prediction
        prediction = model.predict(df)[0]
        prediction_proba = model.predict_proba(df)[0]
        churn_probability = float(prediction_proba[1])
        
        # Calculate confidence
        confidence = float(max(prediction_proba))
        
        return PredictionResponse(
            churn_prediction=int(prediction),
            churn_label="Yes" if prediction == 1 else "No",
            churn_probability=churn_probability,
            confidence=confidence
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.post("/predict_batch", response_model=List[PredictionResponse])
async def predict_batch(customers: List[CustomerData]):
    """
    Batch prediction for multiple customers
    
    Args:
        customers: List of customer data
        
    Returns:
        List of churn predictions
    """
    predictions = []
    for customer in customers:
        pred = await predict_churn(customer)
        predictions.append(pred)
    return predictions


@app.get("/model_info")
async def model_info():
    """Get model information"""
    if metadata is None:
        raise HTTPException(status_code=500, detail="Metadata not available")
    
    return {
        "model_name": metadata.get("best_model", "unknown"),
        "model_metrics": metadata.get("model_metrics", {}),
        "features": {
            "categorical": metadata.get("categorical_features", []),
            "numeric": metadata.get("numeric_features", [])
        }
    }


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "status": "running",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict_batch",
            "model_info": "/model_info",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT
    )
