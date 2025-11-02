#!/bin/bash

# Deployment script for Rifle Posture MLOps Pipeline
# Usage: ./deploy.sh [environment]
# Example: ./deploy.sh production

set -e  # Exit on error

ENVIRONMENT=${1:-development}
PROJECT_NAME="rifle-posture-mlops"

echo "================================================"
echo "Deploying $PROJECT_NAME to $ENVIRONMENT"
echo "================================================"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
print_status "Checking prerequisites..."

if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed!"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    print_error "Docker Compose is not installed!"
    exit 1
fi

print_status "Prerequisites check passed ✓"

# Create necessary directories
print_status "Creating directories..."
mkdir -p models
mkdir -p logs
mkdir -p data
mkdir -p mlflow_data

# Set environment variables
print_status "Setting environment variables..."
export ENVIRONMENT=$ENVIRONMENT
export COMPOSE_PROJECT_NAME=$PROJECT_NAME

# Build Docker images
print_status "Building Docker images..."
cd docker
docker-compose build --no-cache

# Stop existing containers
print_status "Stopping existing containers..."
docker-compose down

# Start MLflow first
print_status "Starting MLflow server..."
docker-compose up -d mlflow
sleep 10

# Register model with MLflow
print_status "Registering model with MLflow..."
cd ..
python3 << EOF
from src.utils.mlflow_model_registry import ModelRegistry

registry = ModelRegistry(tracking_uri="http://localhost:5000")

# Register your model
metadata = {
    "accuracy": 0.95,
    "precision": 0.94,
    "recall": 0.93,
    "f1_score": 0.94,
    "environment": "$ENVIRONMENT"
}

try:
    run_id = registry.register_model(
        model_path="models/posture_classifier_v1.pkl",
        model_name="rifle-posture-classifier",
        model_type="sklearn",
        metadata=metadata
    )
    print(f"Model registered with run_id: {run_id}")
    
    # Promote to production
    registry.promote_model("rifle-posture-classifier", version=1, stage="Production")
    print("Model promoted to Production")
except Exception as e:
    print(f"Error registering model: {e}")
EOF

cd docker

# Start all services
print_status "Starting all services..."
docker-compose up -d

# Wait for services to be healthy
print_status "Waiting for services to be healthy..."
sleep 15

# Health checks
print_status "Running health checks..."

# Check API
if curl -f http://localhost:8000/health > /dev/null 2>&1; then
    print_status "API is healthy ✓"
else
    print_error "API health check failed ✗"
    docker-compose logs api
    exit 1
fi

# Check MLflow
if curl -f http://localhost:5000/health > /dev/null 2>&1; then
    print_status "MLflow is healthy ✓"
else
    print_warning "MLflow health check failed (this might be okay)"
fi

# Check Prometheus
if curl -f http://localhost:9090/-/healthy > /dev/null 2>&1; then
    print_status "Prometheus is healthy ✓"
else
    print_warning "Prometheus health check failed"
fi

# Check Grafana
if curl -f http://localhost:3000/api/health > /dev/null 2>&1; then
    print_status "Grafana is healthy ✓"
else
    print_warning "Grafana health check failed"
fi

# Show running containers
print_status "Running containers:"
docker-compose ps

echo ""
echo "================================================"
echo "Deployment Complete! 🚀"
echo "================================================"
echo ""
echo "Services available at:"
echo "  • API:        http://localhost:8000"
echo "  • API Docs:   http://localhost:8000/docs"
echo "  • MLflow:     http://localhost:5000"
echo "  • Prometheus: http://localhost:9090"
echo "  • Grafana:    http://localhost:3000 (admin/admin)"
echo ""
echo "To view logs: docker-compose logs -f [service_name]"
echo "To stop: docker-compose down"
echo "================================================"