"""Haar wavelet features, following Karami et al. (2011)."""

import numpy as np


def haar_dwt2(img):
    """One level of the 2D Haar wavelet transform.

    img: 2D array (rows x cols).
    Returns cA, (cH, cV, cD), each about half the size of img in both directions.
    Must match pywt.dwt2(img, 'haar').
    """
    rows, cols = img.shape
    img = np.pad(img, ((0, rows % 2), (0, cols % 2)), mode="edge")
    #img[start_row:end_row:step, start_col:end_col:step]
    #a b
    #c d
    a = img[0::2, 0::2]         # top-left
    b = img[0::2, 1::2]         # top-right  
    c = img[1::2, 0::2]         # bottom-left
    d = img[1::2, 1::2]         # bottom-right
    cA = (a + b + c + d) / 2
    cH = (a + b - c - d) / 2   # top − bottom
    cV = (a - b + c - d) / 2   # left − right
    cD = (a - b - c + d) / 2
    return cA, (cH, cV, cD)                        


def wavedec2(img, levels):
    """Several levels: apply haar_dwt2 again to each new cA.

    Returns a list where result[k - 1] is (cA_k, (cH_k, cV_k, cD_k)) for level k.
    For a 200 x 300 image, as in the paper, cA sizes are 100x150, 50x75, 25x38, 13x19, 7x10, 4x5, 2x3.
    """
    result = []
    current = img
    for _ in range(levels):
        cA, details = haar_dwt2(current)    # details = (cH, cV, cD)
        result.append((cA, details))
        current = cA
    return result


def paper_features(img):
    """The paper's 92 features for a 200 x 300 image.

    CA6, CH6, CV6, CD6 (4x5 each) + CH7, CD7 (2x3 each), each flattened row by row.
    Returns a 1D array of length 92.
    """
    wavelet_decomposition = wavedec2(img, 7)
    cA6, (cH6, cV6, cD6) = wavelet_decomposition[5]
    _, (cH7, _, cD7) = wavelet_decomposition[6]
    return np.concatenate([cA6.flatten(), cH6.flatten(), cV6.flatten(), cD6.flatten(),
                           cH7.flatten(), cD7.flatten()])
