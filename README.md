# Rifle Shooter Posture Classification - MLOps Pipeline

Complete MLOps implementation for deploying and monitoring a rifle shooter posture classification model that identifies good, bad, and relaxed postures.

## 🎯 Features

- **Model Registry**: MLflow-based model versioning and management
- **REST API**: FastAPI-based serving with automatic documentation
- **Containerization**: Docker and Docker Compose setup
- **CI/CD Pipeline**: GitHub Actions for automated testing and deployment
- **Monitoring**: Prometheus + Grafana dashboards
- **Data Drift Detection**: Automated drift detection and alerting
- **Load Testing**: Locust-based performance testing
- **Model Retraining**: Automated retraining pipeline

## 📋 Prerequisites

- Python 3.10+
- Docker & Docker Compose
- Git

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/rifle-posture-mlops.git
cd rifle-posture-mlops
```

### 2. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Place Your Trained Model

```bash
# Copy your trained model to the models directory
cp /path/to/your/posture_classifier_v1.pkl models/
```

### 4. Deploy with Docker

```bash
chmod +x deploy.sh
./deploy.sh production
```

## 📁 Project Structure

```
rifle-posture-mlops/
├── src/
│   ├── api/                    # FastAPI application
│   ├── monitoring/             # Metrics and drift detection
│   ├── training/               # Retraining pipeline
│   └── utils/                  # Utilities
├── models/                     # Trained models
├── tests/                      # Unit and load tests
├── docker/                     # Docker configurations
├── configs/                    # Configuration files
├── .github/workflows/          # CI/CD pipelines
└── README.md
```

## 🔧 Configuration

### Model Configuration (`configs/model_config.yaml`)

```yaml
model_name: rifle-posture-classifier
input_shape: [224, 224, 3]
classes: [good, bad, relaxed]
mlflow_uri: http://localhost:5000
```

## 📊 Monitoring & Observability

### Access Dashboards

- **API Documentation**: http://localhost:8000/docs
- **MLflow UI**: http://localhost:5000
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin/admin)

### Key Metrics Tracked

1. **Prediction Metrics**
   - Total predictions
   - Class distribution
   - Confidence scores
   - Inference time

2. **System Metrics**
   - API latency (p50, p95, p99)
   - Error rates
   - Active requests

3. **Model Health**
   - Data drift detection
   - Model performance degradation
   - Feature drift

## 🧪 Testing

### Run Unit Tests

```bash
pytest tests/ -v --cov=src
```

### Run Load Tests

```bash
locust -f tests/load_test.py --host http://localhost:8000
```

## 🔄 Model Retraining

### Manual Retraining

```bash
python src/training/retraining_pipeline.py \
    --data-path data/new_training_data \
    --model-path models/posture_classifier_v2.pkl
```

### Automated Retraining

Configure in `configs/model_config.yaml`:

```yaml
retraining_schedule: "0 2 * * 0"  # Every Sunday at 2 AM
```

## 📡 API Usage

### Single Prediction

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("shooter_image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

```json
{
  "predicted_class": "good",
  "confidence": 0.95,
  "probabilities": {
    "good": 0.95,
    "bad": 0.03,
    "relaxed": 0.02
  },
  "inference_time": 0.123,
  "timestamp": "2025-01-15T10:30:00"
}
```

### Batch Prediction

```python
files = [
    ("files", open("image1.jpg", "rb")),
    ("files", open("image2.jpg", "rb"))
]
response = requests.post("http://localhost:8000/predict/batch", files=files)
```

### Health Check

```bash
curl http://localhost:8000/health
```

## 🔐 Security Best Practices

1. **API Security**
   - Add API key authentication
   - Implement rate limiting
   - Use HTTPS in production

2. **Model Security**
   - Encrypt model files
   - Implement input validation
   - Monitor for adversarial attacks

## 🚀 Deployment

### Production Deployment

1. **Set Environment Variables**

```bash
export MLFLOW_TRACKING_URI=http://your-mlflow-server:5000
export MODEL_STAGE=Production
```

2. **Deploy to Cloud**

```bash
# AWS ECS/EKS
docker build -t rifle-posture-api -f docker/Dockerfile .
docker tag rifle-posture-api:latest <ecr-repo>:latest
docker push <ecr-repo>:latest

# Google Cloud Run
gcloud run deploy rifle-posture-api \
    --image gcr.io/<project-id>/rifle-posture-api \
    --platform managed
```

## 📈 Scaling

### Horizontal Scaling

Update `docker-compose.yml`:

```yaml
api:
  deploy:
    replicas: 4
```

### Load Balancing

Use Nginx or cloud load balancers for distributing traffic.

## 🐛 Troubleshooting

### Model Not Loading

```bash
# Check MLflow connection
curl http://localhost:5000/health

# Check model registry
mlflow models list
```

### High Latency

```bash
# Check API logs
docker-compose logs api

# Monitor metrics
curl http://localhost:8000/metrics
```

## 📝 CI/CD Pipeline

GitHub Actions workflow automatically:
1. Runs tests on push
2. Builds Docker images
3. Deploys to staging/production
4. Runs performance tests

### Required Secrets

```
DOCKER_USERNAME
DOCKER_PASSWORD
DEPLOY_HOST
DEPLOY_USER
DEPLOY_SSH_KEY
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License.

## 📞 Support

For issues and questions:
- Create an issue on GitHub
- Email: support@example.com

## 🙏 Acknowledgments

- MLflow for experiment tracking
- FastAPI for the web framework
- Prometheus & Grafana for monitoring