# Advanced Features & Deployment Guide

## 🎓 Advanced Topics

### 1. Hyperparameter Tuning

Use GridSearchCV or RandomizedSearchCV for optimal parameters:

```python
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.01, 0.1],
}

xgb_model = XGBClassifier()
grid_search = GridSearchCV(xgb_model, param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)
```

### 2. Class Imbalance Handling

Telecom churn datasets are imbalanced (70-30 ratio). Handle with:

```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', 
                                     classes=np.unique(y_train),
                                     y=y_train)

# Use in model training
model.fit(X_train, y_train, class_weight=dict(enumerate(class_weights)))
```

### 3. Feature Importance

Extract and visualize feature importance:

```python
# XGBoost
xgb_importance = xgb_model.feature_importances_

# Sklearn
rf_importance = rf_model.feature_importances_

# SHAP (best for explanations)
shap_values = explainer.shap_values(X_test)
```

### 4. Model Monitoring

Track model performance over time:

```python
def monitor_model_performance(y_true, y_pred, timestamp):
    metrics = {
        'timestamp': timestamp,
        'roc_auc': roc_auc_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'data_drift': calculate_drift(y_true)
    }
    save_to_database(metrics)
```

---

## 🚀 Production Deployment

### AWS Deployment

```bash
# Push image to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com

# Tag and push
docker tag churn-api:latest <account>.dkr.ecr.us-east-1.amazonaws.com/churn-api:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/churn-api:latest

# Deploy to ECS or EKS
```

### Azure Deployment

```bash
# Create Azure Container Registry
az acr create --resource-group myResourceGroup --name myregistry --sku Basic

# Build and push
az acr build --registry myregistry --image churn-api:latest .

# Deploy to Container Instances or App Service
```

### GCP Deployment

```bash
# Push to Container Registry
docker tag churn-api:latest gcr.io/my-project/churn-api:latest
docker push gcr.io/my-project/churn-api:latest

# Deploy to Cloud Run
gcloud run deploy churn-api --image gcr.io/my-project/churn-api:latest
```

---

## 📊 Monitoring & Logging

### Structured Logging

```python
import logging
import json

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            'timestamp': record.created,
            'level': record.levelname,
            'message': record.getMessage(),
            'module': record.module
        }
        return json.dumps(log_data)

handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)
```

### Performance Metrics

Track key metrics:

```python
# Response time
import time
start = time.time()
prediction = model.predict(X)
response_time = time.time() - start

# Memory usage
import psutil
memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

# Prediction volume
prediction_count += 1
```

---

## 🔒 Security Considerations

### API Authentication

Add JWT authentication:

```python
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer

security = HTTPBearer()

@app.post("/predict")
async def predict_churn(
    customer: CustomerData,
    credentials: HTTPAuthCredentials = Depends(security)
):
    # Verify JWT token
    if not verify_token(credentials.credentials):
        raise HTTPException(status_code=401, detail="Invalid token")
    # ... rest of prediction logic
```

### Rate Limiting

Prevent abuse:

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/predict")
@limiter.limit("100/minute")
async def predict_churn(request: Request, customer: CustomerData):
    # ... prediction logic
```

### Input Validation

Strict validation is built in with Pydantic, but add additional checks:

```python
@validator('tenure')
def validate_tenure(cls, v):
    if not 0 <= v <= 72:
        raise ValueError('Tenure must be between 0 and 72')
    return v
```

---

## 🧪 Testing

### Unit Tests

```python
# tests/test_model.py
import pytest
from src.model_trainer import ModelTrainer

def test_model_training():
    trainer = ModelTrainer()
    # Load sample data
    X_train, X_test, y_train, y_test = load_sample_data()
    
    # Train model
    trainer.train_xgboost(X_train, y_train)
    
    # Evaluate
    metrics = trainer.evaluate_model(
        trainer.trained_models['xgboost'],
        X_test, y_test, 'xgboost'
    )
    
    assert metrics['roc_auc'] > 0.75
    assert metrics['f1'] > 0.6
```

### Integration Tests

```python
# tests/test_api.py
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_predict_endpoint():
    response = client.post("/predict", json=sample_customer)
    assert response.status_code == 200
    assert "churn_probability" in response.json()
```

---

## 📈 Model Improvement

### Data Augmentation

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_train, y_train)
```

### Ensemble Methods

```python
from sklearn.ensemble import VotingClassifier

ensemble = VotingClassifier(
    estimators=[
        ('xgb', xgb_model),
        ('rf', rf_model),
        ('lr', lr_model)
    ],
    voting='soft'
)
ensemble.fit(X_train, y_train)
```

### Cross-Validation

```python
from sklearn.model_selection import cross_validate

scores = cross_validate(
    model, X_train, y_train,
    cv=5,
    scoring=['roc_auc', 'f1', 'precision', 'recall']
)
```

---

## 🔧 Troubleshooting

### Common Issues

**Issue**: Model predictions are always the same
- **Solution**: Check for feature scaling, class imbalance

**Issue**: API timeout on large batch predictions
- **Solution**: Increase timeout, implement async processing

**Issue**: Docker build fails
- **Solution**: Clear cache (`docker system prune`), check dependencies

---

## 📚 Further Reading

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [FastAPI Best Practices](https://fastapi.tiangolo.com/)
- [Streamlit Best Practices](https://docs.streamlit.io/library/get-started)
- [MLOps Best Practices](https://ml-ops.systems/)

---

## 🎯 Performance Optimization

### Model Optimization

```python
# Convert to ONNX for faster inference
import onnx
import skl2onnx

initial_type = [('float_input', FloatTensorType([None, 19]))]
onnx_model = convert_sklearn(xgb_model, initial_types=initial_type)
```

### Caching

```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def predict_with_cache(features_tuple):
    # Convert back to array and predict
    X = np.array([features_tuple])
    return model.predict(X)
```

### Async Processing

```python
from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor(max_workers=4)

@app.post("/predict_async")
async def predict_async(customer: CustomerData):
    # Run prediction in thread pool
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        executor,
        make_prediction,
        customer
    )
    return result
```

---

**Last Updated**: January 2024
**Version**: 1.0.0
