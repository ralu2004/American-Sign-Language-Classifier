"""Multi-layer perceptron, based on Karami et al. (2011).

92 inputs -> 21 hidden neurons (tanh) -> outputs, in one of three variants:
  "binary"   the paper: 5 linear outputs, each class a 5-bit code of -1/+1, MSE loss
  "onehot"   one linear output per class: +1 for the class, -1 elsewhere, MSE loss
  "softmax"  one output per class, turned into probabilities, cross-entropy loss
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


def softmax(Y):
    E = np.exp(Y - Y.max(axis=1, keepdims=True))     # subtract max to avoid overflow
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(P, T):
    """Mean over photos of -log(probability given to the correct class). T: one-hot of 0/1."""
    p_correct = (P * T).sum(axis=1)       # probability of the right letter, per photo
    return -np.mean(np.log(p_correct))


class MLP:
    def __init__(self, n_in, n_hidden, n_classes, output="binary", seed=0):
        """output: "binary" (the paper's 5-bit code), "onehot" or "softmax"."""
        self.output = output
        self.n_classes = n_classes
        n_out = 5 if output == "binary" else n_classes
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def targets(self, y):
        """Class indices -> what the network should output for them."""
        if self.output == "binary":
            return encode(y)
        if self.output == "onehot":
            return np.eye(self.n_classes)[y] * 2 - 1
        if self.output == "softmax":
            return np.eye(self.n_classes)[y]

    def loss(self, Y, T):
        """Cross-entropy for softmax, MSE for binary and one-hot."""
        if self.output == "softmax":
            return cross_entropy(softmax(Y), T)
        return mse(Y, T)

    def forward(self, X):
        """X (n, n_in) -> outputs Y (n, n_out). Saves X and the hidden layer H for backward."""
        self.X = X
        self.H = np.tanh(X @ self.W1 + self.b1)
        return self.H @ self.W2 + self.b2

    def backward(self, Y, T):
        """Gradients of the loss with respect to W1, b1, W2, b2."""
        if self.output == "softmax":
            dY = (softmax(Y) - T) / len(Y)  # derivative of cross-entropy with respect to Y
        else:
            dY = 2 * (Y - T) / Y.size    # derivative of MSE with respect to Y
        dW2 = self.H.T @ dY              # derivative of the loss with respect to W2
        db2 = dY.sum(axis=0)             # ... b2
        dH = dY @ self.W2.T              # ... H
        dZ = dH * (1 - self.H ** 2)      # derivative of tanh
        dW1 = self.X.T @ dZ              # ... W1
        db1 = dZ.sum(axis=0)             # ... b1
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def fit(self, X, y, epochs=6000, lr=0.01, momentum=0.9):
        """Full-batch gradient descent with momentum. y: class indices. Returns the loss of every epoch."""
        T = self.targets(y)
        velocities = {name: np.zeros_like(getattr(self, name)) for name in ["W1", "b1", "W2", "b2"]}
        losses = []
        for _ in range(epochs):
            Y = self.forward(X)
            losses.append(self.loss(Y, T))
            grads = self.backward(Y, T)
            for name in grads:
                velocities[name] = momentum * velocities[name] - lr * grads[name]
                setattr(self, name, getattr(self, name) + velocities[name])
        return losses

    def predict(self, X):
        """Class indices for X: the nearest code for binary, the highest output otherwise."""
        Y = self.forward(X)
        if self.output == "binary":
            return decode(Y, self.n_classes)
        else:
            return np.argmax(Y, axis=1)