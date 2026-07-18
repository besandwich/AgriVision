import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from tensorflow.keras.preprocessing import image_dataset_from_directory

from config import (
    TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
)

# -----------------------------------------------------
# Create results folder
# -----------------------------------------------------

os.makedirs("results", exist_ok=True)

# -----------------------------------------------------
# Load Test Dataset
# -----------------------------------------------------

print("Loading Test Dataset...")

test_dataset = image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = test_dataset.class_names

print("\nClass Names:")
for i, name in enumerate(class_names):
    print(f"{i} : {name}")

# -----------------------------------------------------
# Load Model
# -----------------------------------------------------

print("\nLoading Best Model...")

model = tf.keras.models.load_model("models/best_model.keras")

# -----------------------------------------------------
# Evaluate
# -----------------------------------------------------

print("\nEvaluating Model...\n")

loss, accuracy = model.evaluate(test_dataset, verbose=1)

print(f"\nTest Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy:.4f}")

# -----------------------------------------------------
# Collect Images and Labels
# -----------------------------------------------------

all_images = []
all_labels = []

for images, labels in test_dataset:
    all_images.append(images)
    all_labels.append(labels)

all_images = tf.concat(all_images, axis=0)
all_labels = tf.concat(all_labels, axis=0)

# -----------------------------------------------------
# Predict
# -----------------------------------------------------

predictions = model.predict(all_images, verbose=1)

y_pred = np.argmax(predictions, axis=1)
y_true = np.argmax(all_labels.numpy(), axis=1)

# -----------------------------------------------------
# Show First 20 Predictions
# -----------------------------------------------------

print("\n")
print("=" * 70)
print("FIRST 20 TEST PREDICTIONS")
print("=" * 70)

for i in range(20):
    true_name = class_names[y_true[i]]
    pred_name = class_names[y_pred[i]]
    confidence = predictions[i][y_pred[i]] * 100

    print(
        f"{i+1:02d}. "
        f"True: {true_name:45} "
        f"Pred: {pred_name:45} "
        f"Conf: {confidence:.2f}%"
    )

# -----------------------------------------------------
# Classification Report
# -----------------------------------------------------

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)

print("\n")
print(report)

with open("results/classification_report.txt", "w") as f:
    f.write(report)

# -----------------------------------------------------
# Confusion Matrix
# -----------------------------------------------------

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(12, 12))

disp.plot(
    ax=ax,
    xticks_rotation=90,
    colorbar=False
)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("results/confusion_matrix.png")

plt.close()

print("\nConfusion Matrix saved to results/confusion_matrix.png")

print("\nEvaluation Completed Successfully!")