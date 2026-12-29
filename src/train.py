from pathlib import Path

import numpy as np

from data import load_mnist
from network import NeuralNetwork

EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.1
VALIDATION_SIZE = 10_000
SEED = 42
WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "weights.npz"


def train(net, X_train, y_train, X_val, y_val, epochs=EPOCHS,
          batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(X_train)
    history = {"loss": [], "val_accuracy": []}

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        total_loss = 0.0

        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            X, y = X_train[batch], y_train[batch]

            total_loss += net.loss(X, y) * len(batch)
            grads = net.backward(y)
            net.update(grads, learning_rate)

        history["loss"].append(total_loss / n)
        history["val_accuracy"].append(net.accuracy(X_val, y_val))
        print(f"Epoch {epoch:2d}/{epochs}  "
              f"loss {history['loss'][-1]:.4f}  "
              f"val accuracy {history['val_accuracy'][-1]:.2%}")

    return history


def main():
    X, y, X_test, y_test = load_mnist()

    order = np.random.default_rng(SEED).permutation(len(X))
    val, tr = order[:VALIDATION_SIZE], order[VALIDATION_SIZE:]

    net = NeuralNetwork(seed=SEED)
    print(f"Starting loss: {net.loss(X[tr[:1000]], y[tr[:1000]]):.4f}")

    train(net, X[tr], y[tr], X[val], y[val])

    print(f"Test accuracy: {net.accuracy(X_test, y_test):.2%}")
    net.save(WEIGHTS_PATH)


if __name__ == "__main__":
    main()