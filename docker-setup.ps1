# Docker Setup Script for Rifle Posture MLOps (PowerShell)
# Usage: .\docker-setup.ps1

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "🐳 RIFLE POSTURE MLOps - DOCKER SETUP" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

function Print-Info {
    param($Message)
    Write-Host "[INFO] $Message" -ForegroundColor Blue
}

function Print-Success {
    param($Message)
    Write-Host "[SUCCESS] $Message" -ForegroundColor Green
}

function Print-Warning {
    param($Message)
    Write-Host "[WARNING] $Message" -ForegroundColor Yellow
}

function Print-Error {
    param($Message)
    Write-Host "[ERROR] $Message" -ForegroundColor Red
}

# Step 1: Check prerequisites
Print-Info "Checking prerequisites..."

if (!(Get-Command docker -ErrorAction SilentlyContinue)) {
    Print-Error "Docker is not installed!"
    exit 1
}

if (!(Get-Command docker-compose -ErrorAction SilentlyContinue)) {
    Print-Error "Docker Compose is not installed!"
    exit 1
}

Print-Success "Prerequisites check passed"

# Step 2: Create required directories
Print-Info "Creating required directories..."

$directories = @(
    "docker\grafana\dashboards",
    "docker\grafana\datasources",
    "models",
    "configs",
    "logs"
)

foreach ($dir in $directories) {
    if (!(Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

Print-Success "Directories created"

# Step 3: Check if model exists
Print-Info "Checking for model files..."

if (!(Test-Path "posture_classifier_savedmodel")) {
    Print-Error "Model directory 'posture_classifier_savedmodel' not found!"
    Print-Error "Please ensure your model is in the project root directory"
    exit 1
}

if (!(Test-Path "models\classes.pkl")) {
    Print-Warning "classes.pkl not found in models\ directory"
}

if (!(Test-Path "models\label_encoder.pkl")) {
    Print-Warning "label_encoder.pkl not found in models\ directory"
}

Print-Success "Model files found"

# Step 4: Stop existing containers
Print-Info "Stopping existing containers..."
Set-Location docker
docker-compose down -v 2>$null
Print-Success "Existing containers stopped"

# Step 5: Build Docker images
Print-Info "Building Docker images (this may take a few minutes)..."
docker-compose build --no-cache

if ($LASTEXITCODE -ne 0) {
    Print-Error "Docker build failed!"
    Set-Location ..
    exit 1
}

Print-Success "Docker images built successfully"

# Step 6: Start services
Print-Info "Starting all services..."
docker-compose up -d

if ($LASTEXITCODE -ne 0) {
    Print-Error "Failed to start services!"
    Set-Location ..
    exit 1
}

# Step 7: Wait for services
Print-Info "Waiting for services to initialize..."
Start-Sleep -Seconds 15

# Step 8: Check service status
Print-Info "Checking service health..."
docker-compose ps

# Step 9: Wait for health checks
Print-Info "Waiting for health checks to pass..."
Start-Sleep -Seconds 20

# Step 10: Test endpoints
Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan
Print-Info "Testing Endpoints:"
Write-Host "========================================================================" -ForegroundColor Cyan

# Test API
try {
    $response = Invoke-WebRequest -Uri "http://localhost:8000/health" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
    if ($response.StatusCode -eq 200) {
        Print-Success "✓ API is healthy (http://localhost:8000)"
    }
}
catch {
    Print-Warning "✗ API health check failed"
    Print-Info "Check logs with: docker-compose logs api"
}

# Test MLflow
try {
    $response = Invoke-WebRequest -Uri "http://localhost:5000/health" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
    Print-Success "✓ MLflow is healthy (http://localhost:5000)"
}
catch {
    Print-Warning "✗ MLflow health check failed (this might be okay)"
}

# Test Prometheus
try {
    $response = Invoke-WebRequest -Uri "http://localhost:9090/-/healthy" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
    if ($response.StatusCode -eq 200) {
        Print-Success "✓ Prometheus is healthy (http://localhost:9090)"
    }
}
catch {
    Print-Warning "✗ Prometheus health check failed"
}

# Test Grafana
try {
    $response = Invoke-WebRequest -Uri "http://localhost:3000/api/health" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
    if ($response.StatusCode -eq 200) {
        Print-Success "✓ Grafana is healthy (http://localhost:3000)"
    }
}
catch {
    Print-Warning "✗ Grafana health check failed"
}

# Final summary
Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan
Print-Success "🎉 DOCKER SETUP COMPLETE!"
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "📊 Access your services:" -ForegroundColor Yellow
Write-Host "   • API:              http://localhost:8000"
Write-Host "   • API Docs:         http://localhost:8000/docs"
Write-Host "   • MLflow:           http://localhost:5000"
Write-Host "   • Prometheus:       http://localhost:9090"
Write-Host "   • Grafana:          http://localhost:3000"
Write-Host "     └─ Username: admin"
Write-Host "     └─ Password: admin"
Write-Host ""
Write-Host "📝 Useful commands:" -ForegroundColor Yellow
Write-Host "   • View all logs:       docker-compose logs -f"
Write-Host "   • View API logs:       docker-compose logs -f api"
Write-Host "   • Stop services:       docker-compose down"
Write-Host "   • Restart services:    docker-compose restart"
Write-Host "   • Check status:        docker-compose ps"
Write-Host ""
Write-Host "🧪 Test the API:" -ForegroundColor Yellow
Write-Host "   Invoke-WebRequest -Uri http://localhost:8000/health"
Write-Host "   Invoke-WebRequest -Uri http://localhost:8000/model/info"
Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan

Set-Location ..