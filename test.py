import numpy as np
import requests

# Create test data with correct shape
test_data = np.random.rand(5, 33, 4).astype(np.float32)
np.save('test_keypoints.npy', test_data)

# Make prediction
files = {'file': open('test_keypoints.npy', 'rb')}
response = requests.post('http://localhost:8000/predict', files=files)
print(response.json())