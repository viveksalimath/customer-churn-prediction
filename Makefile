.PHONY: help install install-dev run-notebook run-api run-streamlit run-all clean docker-build docker-up docker-down test lint format

help:
	@echo "Customer Churn Prediction - Available Commands"
	@echo "=============================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install          - Install dependencies"
	@echo "  make install-dev      - Install dev dependencies"
	@echo ""
	@echo "Development:"
	@echo "  make run-notebook     - Run Jupyter notebook"
	@echo "  make run-api          - Run FastAPI backend"
	@echo "  make run-streamlit    - Run Streamlit dashboard"
	@echo "  make run-all          - Run all services (parallel)"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build     - Build Docker images"
	@echo "  make docker-up        - Start Docker containers"
	@echo "  make docker-down      - Stop Docker containers"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint             - Run linter (flake8)"
	@echo "  make format           - Format code (black)"
	@echo "  make test             - Run tests"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean            - Clean up cache and logs"
	@echo "  make test-api         - Test API endpoints"
	@echo ""

install:
	pip install -r requirements.txt
	python setup_dirs.py

install-dev:
	pip install -r requirements.txt -r requirements-dev.txt
	python setup_dirs.py

run-notebook:
	jupyter notebook notebooks/01_eda_and_training.ipynb

run-api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

run-streamlit:
	streamlit run app/streamlit_app.py

run-all:
	@echo "Starting all services..."
	@echo "API: http://localhost:8000"
	@echo "Docs: http://localhost:8000/docs"
	@echo "Dashboard: http://localhost:8501"
	@echo ""
	@echo "Run in separate terminals:"
	@echo "Terminal 1: make run-notebook"
	@echo "Terminal 2: make run-api"
	@echo "Terminal 3: make run-streamlit"

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d
	@echo "Services started!"
	@echo "API: http://localhost:8000"
	@echo "Docs: http://localhost:8000/docs"
	@echo "Dashboard: http://localhost:8501"

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

lint:
	flake8 src/ api/ app/ --max-line-length=100 --exclude=__pycache__

format:
	black src/ api/ app/ --line-length=100
	isort src/ api/ app/

test:
	pytest tests/ -v --cov=src

test-api:
	python test_api.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".coverage" -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ .coverage
	rm -rf logs/*.log
	@echo "Cleaned up!"

.DEFAULT_GOAL := help
