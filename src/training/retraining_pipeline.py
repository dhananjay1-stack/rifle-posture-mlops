import mlflow
import mlflow.sklearn
from pathlib import Path
import pickle
import numpy as np
from datetime import datetime
import logging
from typing import Tuple, Dict
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RetrainingPipeline:
    """
    Automated model retraining pipeline with validation and registration
    """
    
    def __init__(self, config_path: str = "configs/model_config.yaml"):
        """
        Initialize retraining pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.model_name = self.config.get('model_name', 'rifle-posture-classifier')
        mlflow.set_tracking_uri(self.config.get('mlflow_uri', 'http://localhost:5000'))
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return {}
    
    def load_new_training_data(self, data_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load new training data
        
        Args:
            data_path: Path to new training data
            
        Returns:
            Tuple of (X_train, y_train)
        """
        logger.info(f"Loading new training data from {data_path}")
        # Implement your data loading logic here
        # This is a placeholder
        X_train = np.load(f"{data_path}/X_train.npy")
        y_train = np.load(f"{data_path}/y_train.npy")
        return X_train, y_train
    
    def validate_new_model(self, new_model, X_val: np.ndarray, 
                          y_val: np.ndarray) -> Dict[str, float]:
        """
        Validate new model against validation set
        
        Args:
            new_model: Newly trained model
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Dictionary of validation metrics
        """
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        
        logger.info("Validating new model...")
        
        # Make predictions
        predictions = new_model.predict(X_val)
        
        # Calculate metrics
        accuracy = accuracy_score(y_val, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, predictions, average='weighted'
        )
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        }
        
        logger.info(f"Validation metrics: {metrics}")
        return metrics
    
    def compare_with_production(self, new_metrics: Dict[str, float]) -> bool:
        """
        Compare new model with current production model
        
        Args:
            new_metrics: Metrics from new model
            
        Returns:
            True if new model is better
        """
        try:
            # Load production model metrics
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(
                f"name='{self.model_name}' and current_stage='Production'"
            )
            
            if not versions:
                logger.info("No production model found. New model will be promoted.")
                return True
            
            # Get production model metrics
            prod_run = client.get_run(versions[0].run_id)
            prod_accuracy = float(prod_run.data.params.get('accuracy', 0))
            
            # Compare
            improvement_threshold = self.config.get('improvement_threshold', 0.02)
            new_accuracy = new_metrics['accuracy']
            
            is_better = (new_accuracy - prod_accuracy) >= improvement_threshold
            
            logger.info(f"Production accuracy: {prod_accuracy:.4f}")
            logger.info(f"New model accuracy: {new_accuracy:.4f}")
            logger.info(f"Improvement: {(new_accuracy - prod_accuracy):.4f}")
            
            return is_better
            
        except Exception as e:
            logger.error(f"Error comparing models: {e}")
            return False
    
    def retrain_and_register(self, new_model, new_metrics: Dict[str, float], 
                           model_path: str):
        """
        Register new model to MLflow
        
        Args:
            new_model: Trained model
            new_metrics: Model metrics
            model_path: Path to save model
        """
        with mlflow.start_run(run_name=f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            
            # Log parameters and metrics
            mlflow.log_params(new_metrics)
            mlflow.log_metrics(new_metrics)
            mlflow.log_param("retrain_date", datetime.now().isoformat())
            
            # Save model locally
            with open(model_path, 'wb') as f:
                pickle.dump(new_model, f)
            
            # Log model to MLflow
            mlflow.sklearn.log_model(
                new_model,
                "model",
                registered_model_name=self.model_name
            )
            
            run_id = mlflow.active_run().info.run_id
            logger.info(f"Model registered with run_id: {run_id}")
            
            # Get the new version number
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(f"name='{self.model_name}'")
            latest_version = max([int(v.version) for v in versions])
            
            return latest_version
    
    def promote_to_staging(self, version: int):
        """
        Promote model to staging for testing
        
        Args:
            version: Model version number
        """
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=self.model_name,
            version=version,
            stage="Staging"
        )
        logger.info(f"Model version {version} promoted to Staging")
    
    def promote_to_production(self, version: int):
        """
        Promote model to production
        
        Args:
            version: Model version number
        """
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=self.model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True
        )
        logger.info(f"Model version {version} promoted to Production")
    
    def run_pipeline(self, data_path: str, model_path: str, 
                    auto_promote: bool = False):
        """
        Run complete retraining pipeline
        
        Args:
            data_path: Path to new training data
            model_path: Path to save new model
            auto_promote: Automatically promote to production if better
        """
        logger.info("=" * 60)
        logger.info("Starting Retraining Pipeline")
        logger.info("=" * 60)
        
        # Load new data
        X_train, y_train = self.load_new_training_data(data_path)
        X_val = np.load(f"{data_path}/X_val.npy")
        y_val = np.load(f"{data_path}/y_val.npy")
        
        # Load existing model for retraining or train new one
        # This is where you'd put your actual training code
        logger.info("Training new model...")
        # For example:
        # from your_training_module import train_model
        # new_model = train_model(X_train, y_train)
        
        # For demonstration, load existing model
        with open("models/posture_classifier_v1.pkl", 'rb') as f:
            new_model = pickle.load(f)
        
        # Validate
        new_metrics = self.validate_new_model(new_model, X_val, y_val)
        
        # Compare with production
        is_better = self.compare_with_production(new_metrics)
        
        if is_better:
            logger.info("✓ New model is better than production!")
            
            # Register model
            version = self.retrain_and_register(new_model, new_metrics, model_path)
            
            # Promote to staging
            self.promote_to_staging(version)
            
            # Auto-promote to production if enabled
            if auto_promote:
                logger.info("Auto-promoting to production...")
                self.promote_to_production(version)
            else:
                logger.info("Model in staging. Manual promotion required.")
        else:
            logger.info("✗ New model not better than production. Not promoting.")
        
        logger.info("=" * 60)
        logger.info("Retraining Pipeline Complete")
        logger.info("=" * 60)


# Script for running retraining
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run model retraining pipeline")
    parser.add_argument("--data-path", type=str, required=True,
                       help="Path to new training data")
    parser.add_argument("--model-path", type=str, 
                       default="models/posture_classifier_retrained.pkl",
                       help="Path to save retrained model")
    parser.add_argument("--auto-promote", action="store_true",
                       help="Automatically promote to production if better")
    
    args = parser.parse_args()
    
    pipeline = RetrainingPipeline()
    pipeline.run_pipeline(args.data_path, args.model_path, args.auto_promote)