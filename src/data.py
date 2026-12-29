from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_PATH = "data/mnist.npz"


def one_hot(labels, num_classes=10):
    encoded = np.zeros((labels.size, num_classes))
    encoded[np.arange(labels.size), labels] = 1.0
    return encoded


def preprocess(images):
    return images.reshape(len(images), -1).astype(np.float64) / 255.0


def load_mnist(path=DATA_PATH):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(MNIST_URL, path)

    with np.load(path) as f:
        X_train, y_train = f["x_train"], f["y_train"]
        X_test, y_test = f["x_test"], f["y_test"]

    return preprocess(X_train), one_hot(y_train), preprocess(X_test), one_hot(y_test)


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    print("X_train", X_train.shape, "y_train", y_train.shape)
    print("X_test ", X_test.shape, "y_test ", y_test.shape)

    fig, axes = plt.subplots(2, 5, figsize=(8, 4))
    for ax, image, label in zip(axes.flat, X_train, y_train):
        ax.imshow(image.reshape(28, 28), cmap="gray")
        ax.set_title(f"Label: {label.argmax()}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()