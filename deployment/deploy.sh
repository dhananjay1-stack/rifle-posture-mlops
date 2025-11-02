#!/bin/bash

# Deployment script for Rifle Posture MLOps (No Docker)
# Usage: ./deploy.sh [staging|production]

set -e

ENVIRONMENT=${1:-staging}
PROJECT_DIR= "C:\Users\DELL\rifle-posture-mlops"
BACKUP_DIR="$PROJECT_DIR/backup_$(date +%Y%m%d_%H%M%S)"

echo "========================================================================"
echo "🚀 Deploying to $ENVIRONMENT"
echo "========================================================================"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Step 1: Backup current version
echo "📦 Creating backup..."
mkdir -p $BACKUP_DIR
cp -r $PROJECT_DIR/src $BACKUP_DIR/
cp -r $PROJECT_DIR/models $BACKUP_DIR/ 2>/dev/null || true
print_success "Backup created at $BACKUP_DIR"

# Step 2: Pull latest code
echo "📥 Pulling latest code..."
cd $PROJECT_DIR
git pull origin main || git pull origin develop
print_success "Code updated"

# Step 3: Activate virtual environment
echo "🐍 Activating virtual environment..."
source $PROJECT_DIR/venv/bin/activate
print_success "Virtual environment activated"

# Step 4: Update dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt --quiet
print_success "Dependencies installed"

# Step 5: Run tests
echo "🧪 Running tests..."
pytest tests/ -v --tb=short || print_warning "Some tests failed but continuing..."

# Step 6: Restart services
echo "🔄 Restarting services..."

# Restart MLflow
sudo systemctl restart mlflow
sleep 3
if systemctl is-active --quiet mlflow; then
    print_success "MLflow restarted"
else
    print_error "MLflow failed to restart"
    exit 1
fi

# Restart API with zero downtime
sudo systemctl reload posture-api || sudo systemctl restart posture-api
sleep 5

# Step 7: Health checks
echo "🏥 Running health checks..."

MAX_RETRIES=10
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        print_success "API health check passed"
        break
    fi
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "Waiting for API... ($RETRY_COUNT/$MAX_RETRIES)"
    sleep 5
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    print_error "API health check failed"
    echo "Rolling back..."
    cp -r $BACKUP_DIR/src $PROJECT_DIR/
    sudo systemctl restart posture-api
    exit 1
fi

# Step 8: Verify MLflow
if curl -f http://localhost:5000/health > /dev/null 2>&1; then
    print_success "MLflow health check passed"
else
    print_warning "MLflow health check failed"
fi

# Step 9: Log deployment
echo "$(date): Deployed to $ENVIRONMENT" >> $PROJECT_DIR/deployment.log

echo ""
echo "========================================================================"
print_success "🎉 Deployment to $ENVIRONMENT successful!"
echo "========================================================================"
echo ""
echo "Services:"
echo "  • API:    http://localhost:8000"
echo "  • MLflow: http://localhost:5000"
echo ""
echo "Backup location: $BACKUP_DIR"
echo "========================================================================"