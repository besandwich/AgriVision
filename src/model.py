import tensorflow as tf

from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
)
from tensorflow.keras.models import Model

from config import IMAGE_SIZE, NUM_CLASSES


def build_model():

    inputs = Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))

    x = preprocess_input(inputs)

    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_tensor=x,
    )

    base_model.trainable = False

    x = base_model.output

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.3)(x)

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = Model(inputs=inputs, outputs=outputs)

    return model