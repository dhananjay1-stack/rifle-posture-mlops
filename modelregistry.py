
from src.utils.mlflow_model_registry import ModelRegistry

registry = ModelRegistry(tracking_uri="http://localhost:5000")

metadata = {
    "accuracy": 0.86,  # Replace with your actual metrics
    "precision": 0.86,
    "recall": 0.86,
    "f1_score": 0.86,
    "dataset_size": 10000,
    "classes": "good,bad,relaxed"
}

run_id = registry.register_model(
    model_path="models/posture_classifier_v1.h5",
    model_name="rifle-posture-classifier",
    model_type="tensorflow",  # Change if using tensorflow/pytorch
    metadata=metadata
)

registry.promote_model("rifle-posture-classifier", version=1, stage="Production")
print("Model registered and promoted to Production!")
