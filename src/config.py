import os


# Project paths

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "tomato_dataset"
)


TRAIN_DIR = os.path.join(
    DATASET_DIR,
    "train"
)


VAL_DIR = os.path.join(
    DATASET_DIR,
    "val"
)


TEST_DIR = os.path.join(
    DATASET_DIR,
    "test"
)


# Image settings

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32


# Model settings

NUM_CLASSES = 10

LEARNING_RATE = 0.0001


# Training settings

EPOCHS = 20