"""Loading the datasets as grayscale image arrays.

Both loaders return labels as letters ("A", "B", ...), so results from the two datasets can be compared.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def load_asl_alphabet(root, letters, per_class, size=(200, 300), seed=0):
    """Load a random subset of the ASL Alphabet training images.

    root: folder that holds one subfolder per class (A, B, ...).
    letters: which classes to load, e.g. list("ABCDEFGHIKLMNOPQRSTUVWXY").
    per_class: how many images to take from each class.
    size: (rows, cols) after resizing; the paper uses 200 x 300.
    seed: the same seed always picks the same images.
    Returns X with shape (n, rows, cols) as floats in 0..255, and y with the letter of each image.
    """
    rng = np.random.default_rng(seed)
    rows, cols = size
    X, y = [], []
    for letter in letters:
        files = sorted((Path(root) / letter).glob("*.jpg"))
        for i in rng.choice(len(files), size=per_class, replace=False):
            with Image.open(files[i]) as img:
                gray = img.convert("L").resize((cols, rows))  # Python Image Lib wants (width, height)
            X.append(np.asarray(gray, dtype=np.float64))
            y.append(letter)
    return np.stack(X), np.array(y)


def load_sign_mnist(csv_path):
    """Load a Sign MNIST CSV file (train or test).

    Returns X with shape (n, 28, 28) as floats in 0..255, and y with the letter of each image.
    The CSV stores letters as numbers 0-24 (A=0, ..., Y=24; 9 = J and 25 = Z never occur).
    """
    df = pd.read_csv(csv_path)
    y = np.array([chr(ord("A") + label) for label in df["label"]])
    X = df.drop(columns="label").to_numpy(dtype=np.float64).reshape(-1, 28, 28)
    return X, y
