"""CNN architecture — matches dissertation §3.7.2 / §3.7.4."""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def build_cnn(input_features: int, num_classes: int, conv_filters: int = 32,
              conv_kernel: int = 3, dense_units: int = 64) -> tf.keras.Model:
    """
    Faithful reproduction of the dissertation CNN:
      Input → Conv1D(32, k=3, relu) → Flatten → Dense(64, relu) → Dense(n, softmax)

    Activation on output is softmax for both binary and multiclass
    (binary uses num_classes=2 with categorical cross-entropy, consistent with
    the dissertation's UNSW-NB15 setup).
    """
    model = Sequential([
        Input(shape=(input_features, 1)),
        Conv1D(conv_filters, kernel_size=conv_kernel, activation='relu'),
        Flatten(),
        Dense(dense_units, activation='relu'),
        Dense(num_classes, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def get_callbacks(patience: int = 3) -> list:
    return [
        EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True, verbose=1),
    ]
