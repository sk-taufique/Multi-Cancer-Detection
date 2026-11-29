
# Model locations
import urllib.request

MODEL_FOLDER = "models"
os.makedirs(MODEL_FOLDER, exist_ok=True)

BRAIN_MODEL_PATH = os.path.join(
    MODEL_FOLDER, "brain_mri_model.keras"
)

BREAST_MODEL_PATH = os.path.join(
    MODEL_FOLDER, "breast_model_optimized.pkl"
)

# Automatically download Brain MRI model from GitHub Release
BRAIN_MODEL_URL = (
    "https://github.com/sk-taufique/Multi-Cancer-Detection/"
    "releases/download/v1.0.0/brain_mri_model.keras"
)

if not os.path.exists(BRAIN_MODEL_PATH):
    print("Downloading Brain MRI model...")
    urllib.request.urlretrieve(
        BRAIN_MODEL_URL, BRAIN_MODEL_PATH
    )
    print("Brain MRI model downloaded successfully.")

# Load trained models
brain_model = tf.keras.models.load_model(BRAIN_MODEL_PATH)
breast_model = joblib.load(BREAST_MODEL_PATH)
