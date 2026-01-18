@echo off
REM Quick start script for Windows

echo.
echo 🚀 Starting Customer Churn Prediction Project...
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed or not in PATH
    exit /b 1
)

echo ✓ Python found: 
python --version
echo.

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo 📦 Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo 🔌 Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo 📚 Installing dependencies...
pip install -q -r requirements.txt

REM Create directories
echo 📁 Creating directories...
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "data" mkdir data

echo.
echo ✅ Setup complete!
echo.
echo Next steps:
echo.
echo 1️⃣  Run the ML pipeline (Jupyter notebook):
echo    jupyter notebook notebooks/01_eda_and_training.ipynb
echo.
echo 2️⃣  Start the FastAPI backend:
echo    uvicorn api.main:app --reload
echo.
echo 3️⃣  Start the Streamlit dashboard (in another terminal):
echo    streamlit run app/streamlit_app.py
echo.
echo 4️⃣  Or use Docker Compose for everything:
echo    docker-compose up --build
echo.
pause
