import numpy as np


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class NeuralNetwork:
    def __init__(self, input_size=784, hidden_size=128, output_size=10, seed=None):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden_size)),
            "b1": np.zeros(hidden_size),
            "W2": rng.normal(0, 0.01, (hidden_size, output_size)),
            "b2": np.zeros(output_size),
        }

    def forward(self, X):
        p = self.params
        self.X = X                               # (N, 784)
        self.h1 = X @ p["W1"] + p["b1"]          # (N, 128)
        self.a1 = relu(self.h1)                  # (N, 128)
        self.h2 = self.a1 @ p["W2"] + p["b2"]    # (N, 10)
        self.probs = softmax(self.h2)            # (N, 10)
        return self.probs

    def loss(self, X, y):
        probs = self.forward(X)
        return -np.sum(y * np.log(probs + 1e-12)) / len(X)

    def backward(self, y):
        p = self.params
        n = len(y)

        dh2 = (self.probs - y) / n               # (N, 10)
        dW2 = self.a1.T @ dh2                    # (128, 10)
        db2 = dh2.sum(axis=0)                    # (10,)

        dh1 = (dh2 @ p["W2"].T) * (self.h1 > 0)  # (N, 128)
        dW1 = self.X.T @ dh1                     # (784, 128)
        db1 = dh1.sum(axis=0)                    # (128,)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def update(self, grads, learning_rate):
        for name in self.params:
            self.params[name] -= learning_rate * grads[name]

    def predict(self, X):
        return self.forward(X).argmax(axis=1)

    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y.argmax(axis=1))

    def save(self, path):
        np.savez(path, **self.params)

    def load(self, path):
        with np.load(path) as f:
            self.params = {name: f[name] for name in ("W1", "b1", "W2", "b2")}