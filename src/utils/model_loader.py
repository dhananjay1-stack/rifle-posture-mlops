"""
Updated ModelLoader for old TensorFlow SavedModel format
"""

import tensorflow as tf
import pickle
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

class ModelLoader:
    """
    Handles loading and managing the ML model (TensorFlow SavedModel format)
    """
    
    def __init__(self, model_path: str = r"C:\Users\DELL\rifle-posture-mlops\posture_classifier_savedmodel"):
        """
        Initialize ModelLoader
        
        Args:
            model_path: Path to SavedModel directory
        """
        self.model_path = model_path
        self.model = None
        self.infer_fn = None
        self.label_encoder = None
        self.classes = None
        self.loaded_at = None
        
    def load_model(self):
        """
        Load model from SavedModel directory
        """
        try:
            logger.info(f"Loading model from {self.model_path}")
            
            # Load SavedModel
            self.model = tf.saved_model.load(self.model_path)
            
            # Get inference function
            if hasattr(self.model, 'signatures'):
                self.infer_fn = self.model.signatures.get('serving_default')
                if self.infer_fn is None:
                    # Try to get any available signature
                    sigs = list(self.model.signatures.keys())
                    if sigs:
                        self.infer_fn = self.model.signatures[sigs[0]]
                        logger.info(f"Using signature: {sigs[0]}")
            
            # Load label encoder
            label_encoder_path = Path("models/label_encoder.pkl")
            if label_encoder_path.exists():
                with open(label_encoder_path, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                logger.info("Label encoder loaded")
            
            # Load classes
            classes_path = Path("models/classes.pkl")
            if classes_path.exists():
                with open(classes_path, 'rb') as f:
                    self.classes = pickle.load(f)
                logger.info(f"Classes loaded: {self.classes}")
            else:
                # Default classes
                self.classes = np.array([0, 1, 2])  # good, bad, relaxed
            
            self.loaded_at = datetime.now()
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Could not load model: {e}")
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Make prediction using loaded model
        
        Args:
            input_data: Input array for prediction (shape: [batch, 5, 33, 4])
            
        Returns:
            Prediction array with probabilities
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            # Convert to tensor
            input_tensor = tf.constant(input_data, dtype=tf.float32)
            
            # Make prediction
            if self.infer_fn is not None:
                # Use signature function
                output = self.infer_fn(input_tensor)
                
                # Extract predictions from output dictionary
                # The key might vary, try common ones
                for key in ['output_0', 'dense', 'predictions', 'output']:
                    if key in output:
                        predictions = output[key].numpy()
                        break
                else:
                    # If no known key, use the first output
                    predictions = list(output.values())[0].numpy()
            else:
                # Direct call if no signatures
                predictions = self.model(input_tensor).numpy()
            
            return predictions
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise
    
    def predict_class(self, input_data: np.ndarray) -> tuple:
        """
        Predict class label and confidence
        
        Args:
            input_data: Input array
            
        Returns:
            Tuple of (predicted_class_index, confidence, all_probabilities)
        """
        probabilities = self.predict(input_data)
        
        # Get class with highest probability
        if len(probabilities.shape) > 1:
            probabilities = probabilities[0]
        
        predicted_idx = np.argmax(probabilities)
        confidence = probabilities[predicted_idx]
        
        return predicted_idx, confidence, probabilities
    
    def get_model_info(self) -> dict:
        """
        Get information about loaded model
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_path": self.model_path,
            "loaded_at": self.loaded_at.isoformat() if self.loaded_at else None,
            "is_loaded": self.model is not None,
            "has_inference_fn": self.infer_fn is not None,
            "classes": self.classes.tolist() if self.classes is not None else None
        }


# Test the loader
if __name__ == "__main__":
    loader = ModelLoader()
    loader.load_model()
    
    print("✅ Model loaded successfully!")
    print(f"Model info: {loader.get_model_info()}")
    
    # Test prediction with dummy data
    dummy_input = np.random.rand(1, 5, 33, 4).astype(np.float32)
    try:
        pred_idx, conf, probs = loader.predict_class(dummy_input)
        print(f"\n Test prediction:")
        print(f"  Predicted class: {pred_idx}")
        print(f"  Confidence: {conf:.4f}")
        print(f"  All probabilities: {probs}")
    except Exception as e:
        print(f"❌ Test prediction failed: {e}")