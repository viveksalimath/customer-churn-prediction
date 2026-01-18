"""
Example API usage and testing
"""
import requests
import json

# Base URL
BASE_URL = "http://localhost:8000"

# Sample customer data
SAMPLE_CUSTOMER = {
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


def test_health():
    """Test health endpoint"""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")
    return response.status_code == 200


def test_predict():
    """Test prediction endpoint"""
    response = requests.post(
        f"{BASE_URL}/predict",
        json=SAMPLE_CUSTOMER
    )
    print("Prediction:")
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Response: {json.dumps(result, indent=2)}\n")
    return response.status_code == 200


def test_model_info():
    """Test model info endpoint"""
    response = requests.get(f"{BASE_URL}/model_info")
    print("Model Info:")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")
    return response.status_code == 200


def test_batch_predict():
    """Test batch prediction endpoint"""
    customers = [SAMPLE_CUSTOMER, SAMPLE_CUSTOMER.copy()]
    response = requests.post(
        f"{BASE_URL}/predict_batch",
        json=customers
    )
    print("Batch Prediction:")
    print(f"Status: {response.status_code}")
    print(f"Number of predictions: {len(response.json())}\n")
    return response.status_code == 200


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Churn Prediction API")
    print("=" * 60)
    print()
    
    try:
        results = {
            "Health Check": test_health(),
            "Model Info": test_model_info(),
            "Single Prediction": test_predict(),
            "Batch Prediction": test_batch_predict(),
        }
        
        print("=" * 60)
        print("Test Results:")
        print("=" * 60)
        for test_name, passed in results.items():
            status = "✓ PASSED" if passed else "✗ FAILED"
            print(f"{test_name}: {status}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to API at {BASE_URL}")
        print("Make sure the API is running:")
        print("  uvicorn api.main:app --reload")
