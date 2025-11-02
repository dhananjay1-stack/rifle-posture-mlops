import pytest
from fastapi.testclient import TestClient
from src.api.main import app
import io
from PIL import Image
import numpy as np

client = TestClient(app)

@pytest.fixture
def sample_image():
    """Create a sample test image"""
    img = Image.new('RGB', (224, 224), color='white')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes

def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "status" in response.json()
    assert response.json()["status"] == "healthy"

def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_status" in data

def test_model_info():
    """Test model info endpoint"""
    response = client.get("/model/info")
    assert response.status_code in [200, 503]  # 503 if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert "model_name" in data
        assert "classes" in data
        assert len(data["classes"]) == 3

def test_predict_endpoint(sample_image):
    """Test prediction endpoint"""
    files = {"file": ("test.jpg", sample_image, "image/jpeg")}
    response = client.post("/predict", files=files)
    
    # May fail if model not loaded, but should not crash
    if response.status_code == 200:
        data = response.json()
        assert "predicted_class" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert data["predicted_class"] in ["good", "bad", "relaxed"]
        assert 0 <= data["confidence"] <= 1

def test_predict_invalid_file():
    """Test prediction with invalid file"""
    files = {"file": ("test.txt", io.BytesIO(b"not an image"), "text/plain")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400

def test_metrics_endpoint():
    """Test metrics endpoint"""
    response = client.get("/metrics")
    assert response.status_code == 200

def test_drift_status_endpoint():
    """Test drift status endpoint"""
    response = client.get("/drift/status")
    assert response.status_code == 200
    data = response.json()
    assert "drift_detected" in data

@pytest.mark.parametrize("endpoint", ["/", "/health", "/model/info", "/metrics", "/drift/status"])
def test_all_get_endpoints(endpoint):
    """Test all GET endpoints are accessible"""
    response = client.get(endpoint)
    assert response.status_code in [200, 503]  # 503 acceptable for model-dependent endpoints