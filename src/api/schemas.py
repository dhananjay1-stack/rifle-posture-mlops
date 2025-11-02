from pydantic import BaseModel, Field
from typing import Dict, Optional, List
from datetime import datetime

class PredictionResponse(BaseModel):
    """Response model for predictions"""
    predicted_class: str = Field(..., description="Predicted posture class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    probabilities: Dict[str, float] = Field(..., description="Probability for each class")
    inference_time: float = Field(..., description="Inference time in seconds")
    timestamp: str = Field(..., description="Prediction timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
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
        }

class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    message: Optional[str] = None
    model_status: Optional[str] = None
    timestamp: Optional[str] = None
    version: Optional[str] = None

class ModelInfo(BaseModel):
    """Model information response"""
    model_name: str
    model_version: Optional[str] = None
    model_stage: Optional[str] = None
    classes: List[str]
    loaded_at: Optional[str] = None

class MetricsResponse(BaseModel):
    """Metrics response model"""
    total_predictions: int
    average_confidence: float
    class_distribution: Dict[str, int]
    average_inference_time: float
    last_updated: str

class DriftStatus(BaseModel):
    """Data drift status response"""
    drift_detected: bool
    drift_score: float
    last_check: str
    features_drifted: Optional[List[str]] = None