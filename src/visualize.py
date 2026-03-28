import matplotlib.pyplot as plt

def plot_history(history):
    # Accuracy
    plt.plot(history.history['accuracy'], label='train')
    plt.plot(history.history['val_accuracy'], label='val')
    plt.title('Accuracy')
    plt.legend()
    plt.savefig('outputs/plots/accuracy.png')
    plt.clf()

    # Loss
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.title('Loss')
    plt.legend()
    plt.savefig('outputs/plots/loss.png')