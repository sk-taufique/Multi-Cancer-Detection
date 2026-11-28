
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from flask import Flask, request, render_template_string
from PIL import Image
from sklearn.datasets import load_breast_cancer

# Model locations
MODEL_FOLDER = "models"

BRAIN_MODEL_PATH = os.path.join(
    MODEL_FOLDER, "brain_mri_model.keras"
)

BREAST_MODEL_PATH = os.path.join(
    MODEL_FOLDER, "breast_model_optimized.pkl"
)

# Load trained models
brain_model = tf.keras.models.load_model(BRAIN_MODEL_PATH)
breast_model = joblib.load(BREAST_MODEL_PATH)

# Breast cancer feature names
data = load_breast_cancer()
feature_names = list(data.feature_names)

# Brain MRI classes
class_names = [
    "glioma", "meningioma", "notumor", "pituitary"
]

app = Flask(__name__)

# Dashboard
HOME = """
<h1>Multi-Cancer Detection and Analysis System</h1>
<p>Machine Learning Based Detection Platform</p>

<h2>Brain MRI Detection</h2>
<a href="/brain">Open Brain MRI Module</a>

<h2>Breast Cancer Detection</h2>
<a href="/breast">Open Breast Cancer Module</a>

<p>Educational prototype only. Not for medical diagnosis.</p>
"""

# Brain MRI page
BRAIN = """
<h1>Brain MRI Detection</h1>
<form action="/predict_brain" method="post"
      enctype="multipart/form-data">
    <input type="file" name="image"
           accept=".jpg,.jpeg,.png" required>
    <button type="submit">Predict</button>
</form>
<a href="/">Back to Dashboard</a>
"""

# Breast cancer page
BREAST = """
<h1>Breast Cancer Detection</h1>
<form action="/predict_breast" method="post">
{% for feature in features %}
    <label>{{ feature }}</label>
    <input type="number" step="any"
           name="{{ feature }}" required>
    <br><br>
{% endfor %}
<button type="submit">Predict</button>
</form>
<a href="/">Back to Dashboard</a>
"""

# Brain MRI prediction
def predict_brain(image):
    image = image.resize((128, 128)).convert("RGB")
    arr = np.array(image) / 255.0
    arr = np.expand_dims(arr, axis=0)

    probabilities = brain_model.predict(
        arr, verbose=0
    )[0]

    index = int(np.argmax(probabilities))

    return (
        class_names[index],
        float(probabilities[index]) * 100
    )

@app.route("/")
def home():
    return render_template_string(HOME)

@app.route("/brain")
def brain():
    return render_template_string(BRAIN)

@app.route("/breast")
def breast():
    return render_template_string(
        BREAST, features=feature_names
    )

@app.route("/predict_brain", methods=["POST"])
def predict_brain_route():
    file = request.files.get("image")

    if not file or file.filename == "":
        return "Please upload an MRI image."

    image = Image.open(file.stream)
    prediction, confidence = predict_brain(image)

    return f"""
    <h1>Brain MRI Result</h1>
    <h2>Prediction: {prediction.upper()}</h2>
    <p>Model confidence: {confidence:.2f}%</p>
    <a href="/brain">Try Again</a>
    <br><a href="/">Dashboard</a>
    """

@app.route("/predict_breast", methods=["POST"])
def predict_breast_route():
    values = {
        name: float(request.form[name])
        for name in feature_names
    }

    input_data = pd.DataFrame(
        [values], columns=feature_names
    )

    prediction = int(breast_model.predict(input_data)[0])
    probabilities = breast_model.predict_proba(input_data)[0]

    result = "Benign" if prediction == 1 else "Malignant"
    confidence = float(probabilities[prediction]) * 100

    return f"""
    <h1>Breast Cancer Result</h1>
    <h2>Prediction: {result}</h2>
    <p>Model confidence: {confidence:.2f}%</p>
    <a href="/breast">Try Again</a>
    <br><a href="/">Dashboard</a>
    """

if __name__ == "__main__":
    app.run(debug=True)
