import tensorflow as tf

def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Resize images to 96x96 (better for MobileNet)
    x_train = tf.image.resize(x_train, (96, 96)) / 255.0
    x_test = tf.image.resize(x_test, (96, 96)) / 255.0

    return x_train, y_train, x_test, y_test