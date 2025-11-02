from prometheus_client import Counter, Histogram, Gauge, Summary
from datetime import datetime
from collections import defaultdict
import threading
import logging

logger = logging.getLogger(__name__)

class MetricsCollector:
    """
    Collects and manages prediction metrics for monitoring
    """
    
    def __init__(self):
        # Prometheus metrics
        self.prediction_counter = Counter(
            'model_predictions_total',
            'Total number of predictions',
            ['predicted_class']
        )
        
        self.prediction_confidence = Histogram(
            'model_prediction_confidence',
            'Distribution of prediction confidence scores',
            buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
        )
        
        self.inference_time = Histogram(
            'model_inference_time_seconds',
            'Model inference time in seconds',
            buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
        )
        
        self.error_counter = Counter(
            'model_errors_total',
            'Total number of prediction errors',
            ['error_type']
        )
        
        self.active_requests = Gauge(
            'model_active_requests',
            'Number of active prediction requests'
        )
        
        # In-memory metrics storage
        self.lock = threading.Lock()
        self.predictions = []
        self.class_counts = defaultdict(int)
        self.confidence_scores = []
        self.inference_times = []
        self.start_time = datetime.now()
        
    def record_prediction(self, predicted_class: str, confidence: float, 
                         inference_time: float):
        """
        Record a prediction event
        
        Args:
            predicted_class: The predicted class
            confidence: Confidence score
            inference_time: Time taken for inference
        """
        with self.lock:
            # Update Prometheus metrics
            self.prediction_counter.labels(predicted_class=predicted_class).inc()
            self.prediction_confidence.observe(confidence)
            self.inference_time.observe(inference_time)
            
            # Update in-memory metrics
            self.predictions.append({
                'class': predicted_class,
                'confidence': confidence,
                'inference_time': inference_time,
                'timestamp': datetime.now().isoformat()
            })
            
            self.class_counts[predicted_class] += 1
            self.confidence_scores.append(confidence)
            self.inference_times.append(inference_time)
            
            # Keep only last 10000 predictions in memory
            if len(self.predictions) > 10000:
                self.predictions = self.predictions[-10000:]
                self.confidence_scores = self.confidence_scores[-10000:]
                self.inference_times = self.inference_times[-10000:]
    
    def record_error(self, error_type: str):
        """
        Record an error event
        
        Args:
            error_type: Type of error that occurred
        """
        self.error_counter.labels(error_type=error_type).inc()
    
    def get_metrics(self) -> dict:
        """
        Get aggregated metrics
        
        Returns:
            Dictionary containing metrics summary
        """
        with self.lock:
            if not self.predictions:
                return {
                    'total_predictions': 0,
                    'average_confidence': 0.0,
                    'class_distribution': {},
                    'average_inference_time': 0.0,
                    'last_updated': datetime.now().isoformat()
                }
            
            avg_confidence = sum(self.confidence_scores) / len(self.confidence_scores)
            avg_inference_time = sum(self.inference_times) / len(self.inference_times)
            
            # Calculate percentiles
            sorted_confidence = sorted(self.confidence_scores)
            p50_idx = len(sorted_confidence) // 2
            p95_idx = int(len(sorted_confidence) * 0.95)
            p99_idx = int(len(sorted_confidence) * 0.99)
            
            return {
                'total_predictions': len(self.predictions),
                'average_confidence': round(avg_confidence, 4),
                'confidence_p50': round(sorted_confidence[p50_idx], 4),
                'confidence_p95': round(sorted_confidence[p95_idx], 4),
                'confidence_p99': round(sorted_confidence[p99_idx], 4),
                'class_distribution': dict(self.class_counts),
                'average_inference_time': round(avg_inference_time, 4),
                'uptime_seconds': (datetime.now() - self.start_time).total_seconds(),
                'last_updated': datetime.now().isoformat()
            }
    
    def get_recent_predictions(self, limit: int = 100) -> list:
        """
        Get recent predictions
        
        Args:
            limit: Number of recent predictions to return
            
        Returns:
            List of recent predictions
        """
        with self.lock:
            return self.predictions[-limit:]
    
    def reset_metrics(self):
        """Reset all in-memory metrics"""
        with self.lock:
            self.predictions = []
            self.class_counts = defaultdict(int)
            self.confidence_scores = []
            self.inference_times = []
            logger.info("Metrics reset successfully")