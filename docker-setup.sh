#!/bin/bash

# Docker Setup Script for Rifle Posture MLOps
# This script sets up and starts all Docker services

set -e

echo "========================================================================"
echo "🐳 RIFLE POSTURE MLOps - DOCKER SETUP"
echo "========================================================================"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Step 1: Check prerequisites
print_info "Checking prerequisites..."

if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed!"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    print_error "Docker Compose is not installed!"
    exit 1
fi

print_success "Prerequisites check passed"

# Step 2: Create required directories
print_info "Creating required directories..."

mkdir -p docker/grafana/dashboards
mkdir -p docker/grafana/datasources
mkdir -p models
mkdir -p configs
mkdir -p logs

print_success "Directories created"

# Step 3: Check if model exists
print_info "Checking for model files..."

if [ ! -d "posture_classifier_savedmodel" ]; then
    print_error "Model directory 'posture_classifier_savedmodel' not found!"
    print_error "Please ensure your model is in the project root directory"
    exit 1
fi

if [ ! -f "models/classes.pkl" ]; then
    print_warning "classes.pkl not found in models/ directory"
fi

if [ ! -f "models/label_encoder.pkl" ]; then
    print_warning "label_encoder.pkl not found in models/ directory"
fi

print_success "Model files found"

# Step 4: Stop existing containers (if any)
print_info "Stopping existing containers..."
cd docker
docker-compose down -v 2>/dev/null || true
print_success "Existing containers stopped"

# Step 5: Build Docker images
print_info "Building Docker images (this may take a few minutes)..."
docker-compose build --no-cache
print_success "Docker images built successfully"

# Step 6: Start services
print_info "Starting all services..."
docker-compose up -d

# Step 7: Wait for services to be healthy
print_info "Waiting for services to be healthy..."
sleep 10

# Check service health
print_info "Checking service health..."

services=("mlflow" "api" "prometheus" "grafana")
all_healthy=true

for service in "${services[@]}"; do
    if docker-compose ps | grep -q "$service.*Up"; then
        print_success "$service is running"
    else
        print_error "$service failed to start"
        all_healthy=false
    fi
done

# Step 8: Display service status
echo ""
echo "========================================================================"
print_info "Service Status:"
echo "========================================================================"
docker-compose ps

# Step 9: Wait additional time for health checks
print_info "Waiting for health checks to pass..."
sleep 20

# Step 10: Test endpoints
echo ""
echo "========================================================================"
print_info "Testing Endpoints:"
echo "========================================================================"

# Test API
if curl -f http://localhost:8000/health &>/dev/null; then
    print_success "✓ API is healthy (http://localhost:8000)"
else
    print_warning "✗ API health check failed"
    print_info "Check logs with: docker-compose logs api"
fi

# Test MLflow
if curl -f http://localhost:5000/health &>/dev/null; then
    print_success "✓ MLflow is healthy (http://localhost:5000)"
else
    print_warning "✗ MLflow health check failed"
fi

# Test Prometheus
if curl -f http://localhost:9090/-/healthy &>/dev/null; then
    print_success "✓ Prometheus is healthy (http://localhost:9090)"
else
    print_warning "✗ Prometheus health check failed"
fi

# Test Grafana
if curl -f http://localhost:3000/api/health &>/dev/null; then
    print_success "✓ Grafana is healthy (http://localhost:3000)"
else
    print_warning "✗ Grafana health check failed"
fi

# Final summary
echo ""
echo "========================================================================"
print_success "🎉 DOCKER SETUP COMPLETE!"
echo "========================================================================"
echo ""
echo "📊 Access your services:"
echo "   • API:              http://localhost:8000"
echo "   • API Docs:         http://localhost:8000/docs"
echo "   • MLflow:           http://localhost:5000"
echo "   • Prometheus:       http://localhost:9090"
echo "   • Grafana:          http://localhost:3000"
echo "     └─ Username: admin"
echo "     └─ Password: admin"
echo ""
echo "📝 Useful commands:"
echo "   • View all logs:       cd docker && docker-compose logs -f"
echo "   • View API logs:       cd docker && docker-compose logs -f api"
echo "   • Stop services:       cd docker && docker-compose down"
echo "   • Restart services:    cd docker && docker-compose restart"
echo "   • Check status:        cd docker && docker-compose ps"
echo ""
echo "🧪 Test the API:"
echo "   • Health check:        curl http://localhost:8000/health"
echo "   • Model info:          curl http://localhost:8000/model/info"
echo "   • Metrics:             curl http://localhost:8000/metrics"
echo ""
echo "========================================================================"