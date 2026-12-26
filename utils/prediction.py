import numpy as np
import json
import tensorflow as tf
from PIL import Image
from pathlib import Path

MODEL_PATH = "models/plant_disease_model.keras"
CLASS_PATH = "models/class_names.json"

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)


def predict_disease(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)

    predicted_index = np.argmax(predictions[0])

    disease_name = class_names[str(predicted_index)]

    confidence = float(predictions[0][predicted_index]) * 100

    return disease_name, confidence
