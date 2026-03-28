import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2

from data_loader import load_data


def get_gradcam_heatmap(base_model, classifier_model, image, last_conv_layer_name):
    # Get last conv layer output
    last_conv_layer = base_model.get_layer(last_conv_layer_name)

    # Create model: input → conv output
    conv_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=last_conv_layer.output
    )

    # Create classifier model (top layers only)
    classifier_input = tf.keras.Input(shape=last_conv_layer.output.shape[1:])
    x = classifier_input
    for layer in classifier_model.layers[1:]:  # skip base_model
        x = layer(x)

    classifier = tf.keras.models.Model(classifier_input, x)

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(image)
        tape.watch(conv_outputs)

        predictions = classifier(conv_outputs)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)

    return heatmap.numpy()


def apply_heatmap(image, heatmap):
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = heatmap * 0.4 + image * 255

    return superimposed_img.numpy().astype(np.uint8)


def run_gradcam():
    # Load full model
    model = tf.keras.models.load_model("models/mobilenet_model.keras")

    # Extract base model (MobileNetV2)
    base_model = model.layers[0]

    # Load data
    _, _, x_test, _ = load_data()

    img = x_test[0]
    img_array = np.expand_dims(img, axis=0)

    last_conv_layer_name = "Conv_1"

    heatmap = get_gradcam_heatmap(
        base_model,
        model,
        img_array,
        last_conv_layer_name
    )

    result = apply_heatmap(img, heatmap)

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.imshow(img)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Grad-CAM")
    plt.imshow(result)
    plt.axis('off')

    plt.savefig("outputs/plots/gradcam.png")
    plt.show()


if __name__ == "__main__":
    run_gradcam()