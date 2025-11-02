import tensorflow as tf

# Load with compile=False
model = tf.keras.models.load_model(r"C:\Users\DELL\rifle-posture-mlops\models\posture_classifier_v1.h5", compile=False)

# Save in SavedModel format (more compatible)
model.save('posture_classifier_savedmodel', save_format='tf')

print("Model converted successfully!")
print("Copy the 'posture_classifier_savedmodel' folder to your MLOps project")