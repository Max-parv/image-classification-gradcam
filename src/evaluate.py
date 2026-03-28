import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from data_loader import load_data


def evaluate():
    # Load data
    x_train, y_train, x_test, y_test = load_data()

    # Load trained model
    model = tf.keras.models.load_model("models/mobilenet_model.keras")

    # Predict
    predictions = model.predict(x_test)
    y_pred = np.argmax(predictions, axis=1)

    y_true = y_test.flatten()

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("outputs/plots/confusion_matrix.png")
    plt.clf()

    print("Confusion matrix saved!")


if __name__ == "__main__":
    evaluate()