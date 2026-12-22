# Lab for Lecture 16: PCA (dimensionality reduction)

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L16_pca-dimensionality-reduction_lab_starter.py` (fill in the TODOs) and `S01_L16_pca-dimensionality-reduction_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
```

## Exercise 1: Points near a line

Five points lie close to a straight line. Fit a PCA with 2 components and print the explained variance ratio rounded to 3 places. How much does the first component keep?

**Starter code**

```python
ex1_X = np.array([[2, 1.0], [3, 4.0], [5, 3.0], [6, 7.0], [9, 8.0]])
# TODO: ex1_pca = PCA(n_components=2).fit(ex1_X)
# print("variance ratios:", ex1_pca.explained_variance_ratio_.round(3))
```

**Expected output**

```text
variance ratios: [0.944 0.056]
```

## Exercise 2: Three features down to two

The third feature is almost the sum of the first two, so it adds little new information. Reduce the 3 features to 2 with PCA. Print the shape before and after, and the total variance kept rounded to 3 places.

**Starter code**

```python
ex2_rng = np.random.default_rng(0)
ex2_base = ex2_rng.normal(size=(50, 2))
ex2_X = np.column_stack([ex2_base, ex2_base[:, 0] + ex2_base[:, 1]
                        + 0.1 * ex2_rng.normal(size=50)])
# TODO: ex2_pca = PCA(n_components=2).fit(ex2_X)
# print("before:", ex2_X.shape, "after:", ex2_pca.transform(ex2_X).shape)
# print("variance kept:", round(float(ex2_pca.explained_variance_ratio_.sum()), 3))
```

**Expected output**

```text
before: (50, 3) after: (50, 2)
variance kept: 0.999
```

## Exercise 3: Why scale before PCA

Two unrelated features: one with spread 1, one with spread 1000. Print the explained variance ratios of a full PCA on the raw data, then on data standardized with StandardScaler, rounded to 3 places.

**Starter code**

```python
ex3_rng = np.random.default_rng(1)
ex3_X = np.column_stack([ex3_rng.normal(0, 1, 100), ex3_rng.normal(0, 1000, 100)])
# TODO: ex3_raw = PCA().fit(ex3_X).explained_variance_ratio_
# TODO: ex3_scaled = PCA().fit(StandardScaler().fit_transform(ex3_X)).explained_variance_ratio_
# print("unscaled:", ex3_raw.round(3))
# print("scaled  :", ex3_scaled.round(3))
```

**Expected output**

```text
unscaled: [1. 0.]
scaled  : [0.513 0.487]
```

---

## Solutions

### Exercise 1: Points near a line

```python
ex1_X = np.array([[2, 1.0], [3, 4.0], [5, 3.0], [6, 7.0], [9, 8.0]])
ex1_pca = PCA(n_components=2).fit(ex1_X)
print("variance ratios:", ex1_pca.explained_variance_ratio_.round(3))
```

### Exercise 2: Three features down to two

```python
ex2_rng = np.random.default_rng(0)
ex2_base = ex2_rng.normal(size=(50, 2))
ex2_X = np.column_stack([ex2_base, ex2_base[:, 0] + ex2_base[:, 1]
                        + 0.1 * ex2_rng.normal(size=50)])
ex2_pca = PCA(n_components=2).fit(ex2_X)
print("before:", ex2_X.shape, "after:", ex2_pca.transform(ex2_X).shape)
print("variance kept:", round(float(ex2_pca.explained_variance_ratio_.sum()), 3))
```

### Exercise 3: Why scale before PCA

```python
ex3_rng = np.random.default_rng(1)
ex3_X = np.column_stack([ex3_rng.normal(0, 1, 100), ex3_rng.normal(0, 1000, 100)])
ex3_raw = PCA().fit(ex3_X).explained_variance_ratio_
ex3_scaled = PCA().fit(StandardScaler().fit_transform(ex3_X)).explained_variance_ratio_
print("unscaled:", ex3_raw.round(3))
print("scaled  :", ex3_scaled.round(3))
```
