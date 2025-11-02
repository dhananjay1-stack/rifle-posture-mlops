from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
import numpy as np
import cv2
from PIL import Image
import io
import mlflow
from datetime import datetime
import logging
from typing import Dict, List
import time

from .schemas import PredictionResponse, HealthResponse, ModelInfo
from ..monitoring.metrics import MetricsCollector
from ..monitoring.drift_detector import DriftDetector
from ..utils.model_loader import ModelLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Rifle Shooter Posture Classification API",
    description="MLOps API for predicting shooter posture: good, bad, or relaxed",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
model_loader = ModelLoader(model_path=r"C:\Users\DELL\rifle-posture-mlops\posture_classifier_savedmodel")
metrics_collector = MetricsCollector()
drift_detector = DriftDetector()

# Setup Prometheus metrics
instrumentator = Instrumentator()
instrumentator.instrument(app).expose(app)

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting up API server...")
    model_loader.load_model()
    logger.info("Model loaded successfully")

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return {
        "status": "healthy",
        "message": "Rifle Posture Classification API",
        "version": "1.0.0"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model_loader.model is not None else "not_loaded"
    return {
        "status": "healthy" if model_status == "loaded" else "unhealthy",
        "model_status": model_status,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get current model information"""
    if model_loader.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    model_info = model_loader.get_model_info()
    
    return {
        "model_name": "rifle-posture-classifier",
        "model_version": "1",
        "model_stage": "Production",
        "classes": ["good", "bad", "relaxed"],
        "loaded_at": model_info.get("loaded_at")
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Predict posture from uploaded image or keypoint data
    
    Args:
        file: Image file (jpg, png, etc.) or numpy file with keypoints
        
    Returns:
        Prediction result with confidence scores
    """
    start_time = time.time()
    
    try:
        # Check if it's a numpy file with preprocessed keypoints
        if file.filename.endswith('.npy'):
            contents = await file.read()
            image_input = np.load(io.BytesIO(contents))
            
            # Validate shape - should be (1, 5, 33, 4) or (5, 33, 4)
            if len(image_input.shape) == 3:
                image_input = np.expand_dims(image_input, axis=0)
            
            if image_input.shape[1:] != (5, 33, 4):
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid input shape. Expected (5, 33, 4), got {image_input.shape[1:]}"
                )
        else:
            # Process image file (you'll need to extract keypoints from image)
            # For now, this is a placeholder - you need pose estimation here
            raise HTTPException(
                status_code=400, 
                detail="Image processing not implemented. Please upload preprocessed keypoint data (.npy file) with shape (5, 33, 4)"
            )
        
        # Make prediction using the model loader's predict_class method
        predicted_idx, confidence, probabilities = model_loader.predict_class(image_input)
        
        # Map index to class name
        class_mapping = {0: "good", 1: "bad", 2: "relaxed"}
        predicted_class = class_mapping.get(int(predicted_idx), "unknown")
        
        # Create response
        result = {
            "predicted_class": predicted_class,
            "confidence": float(confidence),
            "probabilities": {
                "good": float(probabilities[0]),
                "bad": float(probabilities[1]),
                "relaxed": float(probabilities[2])
            },
            "inference_time": time.time() - start_time,
            "timestamp": datetime.now().isoformat()
        }
        
        # Collect metrics in background
        if background_tasks:
            background_tasks.add_task(
                metrics_collector.record_prediction,
                predicted_class,
                confidence,
                time.time() - start_time
            )
            background_tasks.add_task(
                drift_detector.check_drift,
                image_input,
                predicted_class
            )
        
        logger.info(f"Prediction: {predicted_class} (confidence: {confidence:.4f})")
        return result
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Batch prediction for multiple keypoint data files
    
    Args:
        files: List of .npy files with keypoint data
        
    Returns:
        List of predictions
    """
    if len(files) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 files per batch")
    
    results = []
    for file in files:
        try:
            # Check if numpy file
            if not file.filename.endswith('.npy'):
                results.append({
                    "filename": file.filename,
                    "error": "Only .npy files supported. Expected shape (5, 33, 4)"
                })
                continue
            
            # Process each file
            contents = await file.read()
            image_input = np.load(io.BytesIO(contents))
            
            # Validate and reshape
            if len(image_input.shape) == 3:
                image_input = np.expand_dims(image_input, axis=0)
            
            if image_input.shape[1:] != (5, 33, 4):
                results.append({
                    "filename": file.filename,
                    "error": f"Invalid shape {image_input.shape[1:]}, expected (5, 33, 4)"
                })
                continue
            
            # Predict
            predicted_idx, confidence, probabilities = model_loader.predict_class(image_input)
            
            class_mapping = {0: "good", 1: "bad", 2: "relaxed"}
            predicted_class = class_mapping.get(int(predicted_idx), "unknown")
            
            results.append({
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": float(confidence),
                "probabilities": {
                    "good": float(probabilities[0]),
                    "bad": float(probabilities[1]),
                    "relaxed": float(probabilities[2])
                }
            })
            
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })
    
    return {"predictions": results, "total": len(files)}

@app.get("/metrics")
async def get_metrics():
    """Get aggregated metrics"""
    return metrics_collector.get_metrics()

@app.get("/drift/status")
async def get_drift_status():
    """Check if data drift is detected"""
    return drift_detector.get_drift_status()

@app.post("/model/reload")
async def reload_model():
    """Reload model (useful after model update)"""
    try:
        model_loader.load_model()
        return {"status": "success", "message": "Model reloaded successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model reload failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)