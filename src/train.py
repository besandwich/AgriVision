import os
import tensorflow as tf

from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from config import (
    TRAIN_DIR,
    VAL_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
)

from model import build_model

# ---------------------------------
# Load Dataset
# ---------------------------------

print("Loading Training Dataset...")

train_dataset = image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

print("Loading Validation Dataset...")

val_dataset = image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

# Improve performance
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
val_dataset = val_dataset.prefetch(AUTOTUNE)

# ---------------------------------
# Build Model
# ---------------------------------

print("\nBuilding DenseNet121 Model...")

model = build_model()

# ---------------------------------
# Compile Model
# ---------------------------------

print("Compiling Model...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------------
# Create models folder
# ---------------------------------

os.makedirs("models", exist_ok=True)

# ---------------------------------
# Callbacks
# ---------------------------------

callbacks = [

    ModelCheckpoint(
        "models/best_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        verbose=1,
    ),
]

# ---------------------------------
# Train
# ---------------------------------

print("\nTraining Started...\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# ---------------------------------
# Save Final Model
# ---------------------------------

model.save("models/final_model.keras")

print("\nTraining Completed Successfully!")