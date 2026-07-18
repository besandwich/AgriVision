import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications.densenet import preprocess_input

from config import (
    TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
)

from disease_info import DISEASE_INFO

# -----------------------------------------------------
# Load Model
# -----------------------------------------------------

MODEL_PATH = "models/best_model.keras"

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model Loaded Successfully!")

# -----------------------------------------------------
# Load Class Names
# -----------------------------------------------------

dataset = image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

CLASS_NAMES = dataset.class_names

# -----------------------------------------------------
# Prediction Function
# -----------------------------------------------------

def predict(image_path):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_jpeg(image, channels=3)

    image = tf.image.resize(image, IMAGE_SIZE)

    image = tf.cast(image, tf.float32)

    image = preprocess_input(image)

    image = tf.expand_dims(image, axis=0)

    predictions = model.predict(image, verbose=0)[0]

    predicted_index = np.argmax(predictions)

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = predictions[predicted_index] * 100

    disease = DISEASE_INFO[predicted_class]

    print("\n")
    print("=" * 65)
    print("        TOMATO DISEASE DETECTION RESULT")
    print("=" * 65)

    print(f"\nDisease      : {disease['name']}")
    print(f"Confidence   : {confidence:.2f}%")

    print("\nSymptoms")
    print("-" * 65)
    print(disease["symptoms"])

    print("\nCause")
    print("-" * 65)
    print(disease["cause"])

    print("\nTreatment")
    print("-" * 65)
    print(disease["treatment"])

    print("\nTop 3 Predictions")
    print("-" * 65)

    top3 = np.argsort(predictions)[::-1][:3]

    for i in top3:
        print(f"{CLASS_NAMES[i]:45} {predictions[i]*100:.2f}%")

    print("=" * 65)


# -----------------------------------------------------
# Main
# -----------------------------------------------------

if __name__ == "__main__":

    image_path = input("\nEnter image path: ").strip().strip('"')

    if not os.path.exists(image_path):

        print("\nImage not found!")

    else:

        predict(image_path)