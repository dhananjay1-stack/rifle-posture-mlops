import numpy as np
from datetime import datetime
from collections import deque
import logging
from scipy import stats
from typing import Optional, Dict

logger = logging.getLogger(__name__)

class DriftDetector:
    """
    Detects data drift in model inputs and predictions
    """
    
    def __init__(self, window_size: int = 1000, drift_threshold: float = 0.05):
        """
        Initialize drift detector
        
        Args:
            window_size: Number of samples to keep for comparison
            drift_threshold: P-value threshold for drift detection
        """
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        
        # Store reference data (baseline)
        self.reference_data = None
        self.reference_predictions = deque(maxlen=window_size)
        
        # Store current window
        self.current_data = deque(maxlen=window_size)
        self.current_predictions = deque(maxlen=window_size)
        
        # Drift status
        self.drift_detected = False
        self.last_check = None
        self.drift_score = 0.0
        self.drift_history = []
        
    def set_reference_data(self, reference_data: np.ndarray, 
                          reference_predictions: np.ndarray):
        """
        Set reference/baseline data for drift comparison
        
        Args:
            reference_data: Reference input data
            reference_predictions: Reference predictions
        """
        self.reference_data = reference_data
        self.reference_predictions = deque(reference_predictions.tolist(), 
                                          maxlen=self.window_size)
        logger.info("Reference data set for drift detection")
    
    def check_drift(self, input_data: np.ndarray, prediction: str):
        """
        Check for data drift
        
        Args:
            input_data: Current input data
            prediction: Current prediction
        """
        # Add to current window
        self.current_data.append(input_data.flatten())
        self.current_predictions.append(prediction)
        
        # Only check drift when we have enough samples
        if len(self.current_data) < 100:
            return
        
        # Perform drift detection every 100 samples
        if len(self.current_data) % 100 == 0:
            self._detect_drift()
    
    def _detect_drift(self):
        """
        Perform statistical drift detection
        """
        try:
            # Convert to arrays
            current_array = np.array(list(self.current_data))
            
            # Feature-level drift detection using Kolmogorov-Smirnov test
            if self.reference_data is not None:
                feature_drift_scores = []
                
                # Sample from reference if it's too large
                ref_sample = self.reference_data[:1000] if len(self.reference_data) > 1000 else self.reference_data
                
                # Check each feature
                num_features = min(current_array.shape[1], ref_sample.shape[1])
                for i in range(min(num_features, 100)):  # Check up to 100 features
                    ref_feature = ref_sample[:, i].flatten()
                    curr_feature = current_array[:, i].flatten()
                    
                    # KS test
                    statistic, p_value = stats.ks_2samp(ref_feature, curr_feature)
                    feature_drift_scores.append(p_value)
                
                # Overall drift score (percentage of features with p < threshold)
                drift_ratio = sum(1 for p in feature_drift_scores if p < self.drift_threshold) / len(feature_drift_scores)
                self.drift_score = drift_ratio
                
                # Detect drift if more than 20% of features show drift
                self.drift_detected = drift_ratio > 0.2
            
            # Prediction distribution drift
            if len(self.reference_predictions) > 0:
                ref_dist = self._get_class_distribution(list(self.reference_predictions))
                curr_dist = self._get_class_distribution(list(self.current_predictions))
                
                # Chi-square test for distribution drift
                pred_drift = self._compare_distributions(ref_dist, curr_dist)
                
                if pred_drift:
                    self.drift_detected = True
                    logger.warning("Prediction distribution drift detected!")
            
            self.last_check = datetime.now()
            
            # Store drift history
            self.drift_history.append({
                'timestamp': self.last_check.isoformat(),
                'drift_detected': self.drift_detected,
                'drift_score': float(self.drift_score)
            })
            
            # Keep only last 1000 drift checks
            if len(self.drift_history) > 1000:
                self.drift_history = self.drift_history[-1000:]
            
            if self.drift_detected:
                logger.warning(f"Data drift detected! Score: {self.drift_score:.4f}")
            
        except Exception as e:
            logger.error(f"Drift detection error: {e}")
    
    def _get_class_distribution(self, predictions: list) -> Dict[str, float]:
        """
        Get class distribution from predictions
        
        Args:
            predictions: List of predictions
            
        Returns:
            Dictionary with class distributions
        """
        from collections import Counter
        counts = Counter(predictions)
        total = len(predictions)
        return {cls: count / total for cls, count in counts.items()}
    
    def _compare_distributions(self, ref_dist: Dict, curr_dist: Dict) -> bool:
        """
        Compare two distributions for significant difference
        
        Args:
            ref_dist: Reference distribution
            curr_dist: Current distribution
            
        Returns:
            True if distributions are significantly different
        """
        # Get all classes
        all_classes = set(list(ref_dist.keys()) + list(curr_dist.keys()))
        
        # Calculate KL divergence
        kl_div = 0.0
        for cls in all_classes:
            p = ref_dist.get(cls, 0.001)  # Small epsilon to avoid log(0)
            q = curr_dist.get(cls, 0.001)
            kl_div += p * np.log(p / q)
        
        # Threshold for significant distribution change
        return kl_div > 0.1
    
    def get_drift_status(self) -> dict:
        """
        Get current drift detection status
        
        Returns:
            Dictionary with drift status information
        """
        return {
            'drift_detected': self.drift_detected,
            'drift_score': float(self.drift_score),
            'last_check': self.last_check.isoformat() if self.last_check else None,
            'samples_in_window': len(self.current_data),
            'drift_history': self.drift_history[-10:]  # Last 10 checks
        }
    
    def reset(self):
        """Reset drift detector"""
        self.current_data.clear()
        self.current_predictions.clear()
        self.drift_detected = False
        self.drift_score = 0.0
        logger.info("Drift detector reset")