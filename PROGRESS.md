# Progress

*Status: partial implementation.*

## Done

### Replication of Karami et al. (2011)

- **Haar wavelet features** (`src/features.py`): NumPy implementation, checked against `pywt`. Images are resized to 200 × 300 and decomposed over 9 levels; the paper's 92 features are CA6, CH6, CV6, CD6 (4 × 5 each) and CH7, CD7 (2 × 3 each).
- **MLP** (`src/mlp.py`): 92 inputs → 21 hidden neurons (tanh) → 5 linear outputs, each letter a 5-bit code of −1/+1, mean squared error, gradient descent with momentum. Backpropagation checked against numerical gradients (relative error about 1e-9).
- **Data:** ASL Alphabet, the 24 static letters (no J, Z), converted to grey. Split 65 / 35 per letter, as in the paper.

### Results

| Experiment | Train | Test |
|---|---|---|
| 20 photos per letter (paper's setup) | 98.1% | 13.7% |
| 100 photos per letter | 55.4% | 29.5% |
| 300 photos per letter | 42.1% | 35.3% |
| 300 per letter, one output per letter, MSE | 35.8% | 31.2% |
| 300 per letter, softmax + cross-entropy | 69.0% | **58.8%** |

The paper reports 100% train and 83.03% test on its own photos (black background, hand cropped). Chance is 1 in 24 (4.2%).

### Findings

- **12 of the paper's 92 features are always 0.** Where a size is odd, the transform repeats the last row or column, so those differences vanish. MATLAB pads the same way, so the paper's network effectively had 80 inputs.
- **The paper's crop is not applied.** It keeps pixels brighter than the mean, which assumes a dark background; in ASL Alphabet the hand is in front of a bright wall.
- **Overfitting, then underfitting.** With 20 photos per letter the network memorises the training set, with 300 it can no longer fit it (42% train accuracy).
- **The 5-bit output code causes many errors.** 58% of the mistakes land on a letter whose code differs by one bit (19%), e.g. O → K, E → A, W → Y.
- **With softmax, the remaining confusions are real look-alikes** (U/V/W, C/D, E/A). Letters that differ by hand orientation (P, H, Q, K) are recognised best and letters that differ by finger details (R, T, U) worst, consistent with coarse features where each number covers a 64 × 64 pixel square.

## Next steps

1. **Finish the MLP study**
   - Run each variant with 3 seeds and report mean ± spread.
   - Larger hidden layer (21 → 64 or 128): with softmax, training accuracy is still only 69%.
   - Add the paper's adaptive learning rate (MATLAB `traingdx`) to complete the replication.
2. **Features**
   - Add finer blocks (levels 4–5) for finger details.
   - Compare with PCA features on the same MLP.
3. **Second dataset**
   - Same pipeline on Sign MNIST (32 × 32, levels 3–4, 72 features), with its official train / test split.
   - Cross-dataset test: train on one dataset, test on the other.
4. **Other methods on the same features**
   - SVM, and a small CNN or a fine-tuned PyTorch model.
