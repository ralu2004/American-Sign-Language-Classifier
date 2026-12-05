"""Multi-layer perceptron, as in Karami et al. (2011).

92 inputs -> 21 hidden neurons (tanh) -> 5 linear outputs, trained on MSE.
Each class is a 5-bit code written with -1/+1.
"""

import numpy as np


def encode(y_idx, n_bits=5):
    """Class indices (n,) -> codes (n, n_bits) of -1/+1.

    class 0 = binary 00000 -> [-1, -1, -1, -1, -1] (lowest bit first)
    class 1 = binary 00001 -> [+1, -1, -1, -1, -1]
    class 2 = binary 00010 -> [-1, +1, -1, -1, -1]
    class 3 = binary 00011 -> [+1, +1, -1, -1, -1]
    class 4 = binary 00100 -> [-1, -1, +1, -1, -1]
    class 5 = binary 00101 -> [+1, -1, +1, -1, -1]
    ...
    """
    codes = np.zeros((len(y_idx), n_bits))
    for i, idx in enumerate(y_idx):
        for k in range(n_bits):
            codes[i, k] = 1 if (idx >> k) & 1 else -1
    return codes


def decode(outputs, n_classes, n_bits=5):
    """Network outputs (n, n_bits) -> class indices (n,): the class whose code is closest."""
    codes = encode(np.arange(n_classes), n_bits)
    result = np.zeros(len(outputs), dtype=int)
    for i, out in enumerate(outputs):
        distances = ((codes - out) ** 2).sum(axis=1)
        result[i] = np.argmin(distances)
    return result


def mse(Y, T):
    """Mean squared error."""
    return np.mean((Y - T) ** 2)


class MLP:
    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def forward(self, X):
        """X (n, n_in) -> outputs Y (n, n_out). Saves X and the hidden layer H for backward."""
        self.X = X
        self.H = np.tanh(X @ self.W1 + self.b1)
        return self.H @ self.W2 + self.b2

    def backward(self, Y, T):
        """Gradients of mse(Y, T) with respect to W1, b1, W2, b2."""
        dY = 2 * (Y - T) / Y.size    # derivative of MSE with respect to Y
        dW2 = self.H.T @ dY          # derivative of MSE with respect to W2
        db2 = dY.sum(axis=0)         # derivative of MSE with respect to b2
        dH = dY @ self.W2.T          # derivative of MSE with respect to H
        dZ = dH * (1 - self.H ** 2)  # derivative of tanh
        dW1 = self.X.T @ dZ          # derivative of MSE with respect to W1
        db1 = dZ.sum(axis=0)         # derivative of MSE with respect to b1
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        
    def fit(self, X, T, epochs=6000, lr=0.01, momentum=0.9):
        """Full-batch gradient descent with momentum. Returns the loss of every epoch."""
        # Later: adaptive learning rate
        velocities = {name: np.zeros_like(getattr(self, name)) for name in ["W1", "b1", "W2", "b2"]}        
        losses = []
        for _ in range(epochs):
            Y = self.forward(X)
            loss = mse(Y, T)
            losses.append(loss)
            grads = self.backward(Y, T)
            for name in grads:
                velocities[name] = momentum * velocities[name] - lr * grads[name]
                setattr(self, name, getattr(self, name) + velocities[name])
        return losses

    def predict(self, X, n_classes):
        """Class indices for X."""
        return decode(self.forward(X), n_classes)