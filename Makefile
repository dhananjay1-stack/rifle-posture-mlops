.PHONY: help install test lint format docker-build docker-up docker-down deploy clean

# Default target
help:
	@echo "Available commands:"
	@echo "  make install       - Install dependencies"
	@echo "  make test          - Run tests"
	@echo "  make lint          - Run linting"
	@echo "  make format        - Format code with black"
	@echo "  make docker-build  - Build Docker images"
	@echo "  make docker-up     - Start all services"
	@echo "  make docker-down   - Stop all services"
	@echo "  make deploy        - Deploy to production"
	@echo "  make register      - Register model with MLflow"
	@echo "  make load-test     - Run load tests"
	@echo "  make clean         - Clean temporary files"

# Install dependencies
install:
	pip install -r requirements.txt
	pip install -e .

# Run tests
test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

# Run linting
lint:
	flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics
	pylint src/

# Format code
format:
	black src/ tests/
	isort src/ tests/

# Build Docker images
docker-build:
	cd docker && docker-compose build

# Start all services
docker-up:
	cd docker && docker-compose up -d
	@echo "Waiting for services to start..."
	@sleep 10
	@echo "Services started!"
	@echo "API: http://localhost:8000"
	@echo "MLflow: http://localhost:5000"
	@echo "Grafana: http://localhost:3000"

# Stop all services
docker-down:
	cd docker && docker-compose down

# View logs
logs:
	cd docker && docker-compose logs -f

# Register model with MLflow
register:
	python -c "from src.utils.mlflow_model_registry import ModelRegistry; \
		registry = ModelRegistry(tracking_uri='http://localhost:5000'); \
		registry.register_model('models/posture_classifier_v1.pkl', 'rifle-posture-classifier'); \
		registry.promote_model('rifle-posture-classifier', 1, 'Production')"

# Run load tests
load-test:
	locust -f tests/load_test.py --headless -u 50 -r 10 -t 2m --host http://localhost:8000

# Full deployment
deploy:
	chmod +x deploy.sh
	./deploy.sh production

# Run retraining pipeline
retrain:
	python src/training/retraining_pipeline.py --data-path data/new_training_data

# Clean temporary files
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".coverage" -exec rm -rf {} +
	rm -rf htmlcov/
	rm -rf dist/
	rm -rf build/

# Development server
dev:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# MLflow UI
mlflow-ui:
	mlflow ui --host 0.0.0.0 --port 5000

# API documentation
docs:
	@echo "API Documentation available at:"
	@echo "http://localhost:8000/docs"
	@echo "http://localhost:8000/redoc"