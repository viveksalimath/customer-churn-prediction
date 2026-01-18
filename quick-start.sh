#!/bin/bash
# Quick start script for the churn prediction project

set -e

echo "🚀 Starting Customer Churn Prediction Project..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed"
    exit 1
fi

echo "✓ Python found: $(python3 --version)"
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -q -r requirements.txt

# Create directories
echo "📁 Creating directories..."
mkdir -p models logs data

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo ""
echo "1️⃣  Run the ML pipeline (Jupyter notebook):"
echo "   jupyter notebook notebooks/01_eda_and_training.ipynb"
echo ""
echo "2️⃣  Start the FastAPI backend:"
echo "   uvicorn api.main:app --reload"
echo ""
echo "3️⃣  Start the Streamlit dashboard (in another terminal):"
echo "   streamlit run app/streamlit_app.py"
echo ""
echo "4️⃣  Or use Docker Compose for everything:"
echo "   docker-compose up --build"
echo ""
