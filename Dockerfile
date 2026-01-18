# Multi-stage Dockerfile for Customer Churn Prediction

# Stage 1: Base Python environment
FROM python:3.11-slim as base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: API server
FROM base as api

WORKDIR /app

COPY . .

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# Stage 3: Streamlit app
FROM base as streamlit

WORKDIR /app

COPY . .

EXPOSE 8501

# Create .streamlit directory
RUN mkdir -p ~/.streamlit

# Create streamlit config
RUN echo '\
[server]\n\
headless = true\n\
port = 8501\n\
enableCORS = false\n\
' > ~/.streamlit/config.toml

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.headless=true"]
