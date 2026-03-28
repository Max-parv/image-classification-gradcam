import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

from data_loader import load_data
from visualize import plot_history


def build_model():
    base_model = MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights='imagenet'
    )

    base_model.trainable = False  # Freeze pretrained layers

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    return model


def train():
    # Load data
    x_train, y_train, x_test, y_test = load_data()

    # Build model
    model = build_model()

    # Compile
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train
    history = model.fit(
        x_train, y_train,
        epochs=5,
        validation_data=(x_test, y_test)
    )

    # Save model (UPDATED FORMAT ✅)
    model.save("models/mobilenet_model.keras")

    # Plot graphs
    plot_history(history)

    return history


if __name__ == "__main__":
    train()