# 🚀 Getting Started Guide

## 5-Minute Quick Start

### Step 1: Navigate to Project
```bash
cd churn-prediction
```

### Step 2: Setup Environment
```bash
# On macOS/Linux
chmod +x quick-start.sh
./quick-start.sh

# On Windows
quick-start.bat
```

### Step 3: Run ML Pipeline
```bash
jupyter notebook notebooks/01_eda_and_training.ipynb
```
This will:
- Load the dataset
- Perform EDA with visualizations
- Train 3 models
- Compare performance
- Generate SHAP explanations
- Save trained models

### Step 4: Start the API (in new terminal)
```bash
make run-api
# or
uvicorn api.main:app --reload
```

Visit: **http://localhost:8000/docs** for interactive API documentation

### Step 5: Start the Dashboard (in new terminal)
```bash
make run-streamlit
# or
streamlit run app/streamlit_app.py
```

Visit: **http://localhost:8501** for the dashboard

---

## Full Installation & Setup

### Prerequisites
- Python 3.9+ ([Download](https://www.python.org/downloads/))
- pip (comes with Python)
- Git ([Download](https://git-scm.com/))
- Docker & Docker Compose (optional, for containerized deployment)

### 1. Clone/Download Project
```bash
# Navigate to the project directory
cd churn-prediction
```

### 2. Create Virtual Environment
```bash
# Create
python -m venv venv

# Activate
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
# Install main dependencies
pip install -r requirements.txt

# (Optional) Install dev dependencies for testing/linting
pip install -r requirements-dev.txt
```

### 4. Setup Project Directories
```bash
python setup_dirs.py
```

---

## Running the Complete Project

### Option 1: Step-by-Step (Recommended for Learning)

**Terminal 1 - ML Pipeline:**
```bash
jupyter notebook notebooks/01_eda_and_training.ipynb
```
- Review EDA visualizations
- See model training progress
- Check SHAP explanations
- Models saved to `models/` directory

**Terminal 2 - API Backend:**
```bash
make run-api
# or: uvicorn api.main:app --reload
```
- API runs on http://localhost:8000
- Swagger docs: http://localhost:8000/docs

**Terminal 3 - Streamlit Dashboard:**
```bash
make run-streamlit
# or: streamlit run app/streamlit_app.py
```
- Dashboard: http://localhost:8501
- 4 interactive pages

### Option 2: Docker Compose (Recommended for Deployment)

**One command to run everything:**
```bash
docker-compose up --build
```

**Access:**
- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501

**Stop services:**
```bash
docker-compose down
```

---

## File Guide

### 📓 Notebooks
- `notebooks/01_eda_and_training.ipynb` - **Start here!** Full ML pipeline

### 🐍 Source Code
- `src/data_loader.py` - Data loading & preprocessing
- `src/model_trainer.py` - Model training & comparison
- `src/explainability.py` - SHAP analysis utilities
- `config.py` - Project configuration

### 🔌 API & Web
- `api/main.py` - FastAPI application (backend)
- `app/streamlit_app.py` - Streamlit dashboard (frontend)

### 📊 Data & Models
- `data/` - Dataset storage
- `models/` - Trained models & artifacts (created after running notebook)

### 🐳 Docker
- `Dockerfile` - Container image definition
- `docker-compose.yml` - Multi-service orchestration

### 📖 Documentation
- `README.md` - Main documentation
- `PROJECT_SUMMARY.md` - Project overview & interview prep
- `ADVANCED.md` - Advanced topics & deployment
- `CHECKLIST.md` - Completion checklist
- `GETTING_STARTED.md` - This file!

### 🔧 Configuration
- `config.py` - Settings and parameters
- `.env.example` - Environment template
- `requirements.txt` - Dependencies
- `Makefile` - Common commands

---

## Common Commands

### Using Makefile (Recommended)

```bash
# Show all available commands
make help

# Setup
make install              # Install dependencies
make install-dev         # Install dev dependencies

# Development
make run-notebook        # Run Jupyter notebook
make run-api            # Run FastAPI server
make run-streamlit      # Run Streamlit dashboard

# Code Quality
make format             # Format code with black
make lint               # Check code with flake8
make test               # Run tests

# Docker
make docker-build       # Build images
make docker-up          # Start containers
make docker-down        # Stop containers

# Utilities
make clean              # Clean cache files
make test-api           # Test API endpoints
```

### Direct Commands (Without Makefile)

```bash
# Jupyter Notebook
jupyter notebook notebooks/01_eda_and_training.ipynb

# API Server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Streamlit Dashboard
streamlit run app/streamlit_app.py

# Docker
docker-compose up --build
docker-compose down

# Code Quality
black src/ api/ app/
flake8 src/ api/ app/
```

---

## API Usage Examples

### 1. Health Check
```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "model_name": "xgboost",
  "message": "API is running and model is ready"
}
```

### 2. Make Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

Response:
```json
{
  "churn_prediction": 1,
  "churn_label": "Yes",
  "churn_probability": 0.72,
  "confidence": 0.85
}
```

### 3. Using Python Requests
```python
import requests

url = "http://localhost:8000/predict"
customer = {
    "gender": "Male",
    "SeniorCitizen": 0,
    # ... other fields
}

response = requests.post(url, json=customer)
print(response.json())
```

### 4. API Testing Script
```bash
python test_api.py
```

---

## Dashboard Features

### 🏠 Dashboard Page
- Model metrics overview
- Performance statistics
- Feature information

### 🔮 Make Prediction Page
- Interactive form with all features
- Real-time risk visualization
- Confidence score display

### 📈 Analytics Page
- Feature importance chart
- Feature distribution
- Model statistics

### ℹ️ Model Info Page
- Detailed model information
- Performance metrics
- Feature lists

---

## Troubleshooting

### Issue: Port already in use
**Solution:**
```bash
# Find process using port 8000
lsof -i :8000

# Kill the process
kill -9 <PID>

# Or use a different port
uvicorn api.main:app --port 8001
```

### Issue: Model not found
**Solution:**
```bash
# Run the notebook first to train and save models
jupyter notebook notebooks/01_eda_and_training.ipynb

# Then verify models exist
ls -la models/
```

### Issue: Docker build fails
**Solution:**
```bash
# Clear Docker cache and rebuild
docker system prune -a
docker-compose build --no-cache

# Or rebuild without cache
docker build --no-cache -t churn-api .
```

### Issue: Out of memory
**Solution:**
```bash
# Reduce batch size in predictions
# Or limit number of samples in SHAP analysis
# See config.py: SHAP_MAX_SAMPLES
```

---

## Project Structure Overview

```
churn-prediction/
├── 📓 notebooks/
│   └── 01_eda_and_training.ipynb    # ML pipeline (START HERE)
│
├── 🐍 src/
│   ├── data_loader.py               # Data utilities
│   ├── model_trainer.py             # Model training
│   └── explainability.py            # SHAP analysis
│
├── 🔌 api/
│   └── main.py                      # FastAPI backend
│
├── 📊 app/
│   └── streamlit_app.py             # Streamlit dashboard
│
├── 🐳 Docker files
│   ├── Dockerfile
│   └── docker-compose.yml
│
├── 📖 Documentation
│   ├── README.md                    # Main docs
│   ├── ADVANCED.md                  # Advanced topics
│   ├── PROJECT_SUMMARY.md           # Summary & interview prep
│   ├── CHECKLIST.md                 # Completion checklist
│   └── GETTING_STARTED.md           # This file
│
├── 🔧 Configuration
│   ├── config.py                    # Settings
│   ├── requirements.txt             # Dependencies
│   ├── Makefile                     # Commands
│   └── .env.example                 # Environment template
│
└── 🧪 Testing & Utilities
    ├── test_api.py                  # API tests
    ├── setup_dirs.py                # Directory setup
    └── quick-start.sh / .bat        # Setup scripts
```

---

## Next Steps

1. **Run the notebook** to train models (5-10 minutes)
2. **Start the API** to test endpoints (1 minute)
3. **Open the dashboard** to explore interactively (1 minute)
4. **Read PROJECT_SUMMARY.md** to prepare for interviews (15 minutes)
5. **Review ADVANCED.md** for production considerations (10 minutes)

---

## Learning Resources

- [Scikit-Learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Docker Documentation](https://docs.docker.com/)

---

## Need Help?

**Check these files:**
1. `README.md` - General overview
2. `ADVANCED.md` - Advanced topics
3. `CHECKLIST.md` - What's included
4. `PROJECT_SUMMARY.md` - Interview preparation
5. Code comments in source files

**Try these commands:**
```bash
# Get help on make commands
make help

# View API documentation
# Visit: http://localhost:8000/docs

# Check logs
docker-compose logs -f
```

---

## You're All Set! 🎉

Your production-grade ML project is ready to go!

**Quick checklist:**
- ✅ Project structure in place
- ✅ Dependencies installable
- ✅ ML pipeline runnable
- ✅ API deployable
- ✅ Dashboard interactive
- ✅ Docker ready
- ✅ Fully documented

**Happy coding!** 🚀

---

**Last Updated**: January 2024
**Version**: 1.0.0
