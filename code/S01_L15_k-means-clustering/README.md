# Lab for Lecture 15: K-means clustering

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L15_k-means-clustering_lab_starter.py` (fill in the TODOs) and `S01_L15_k-means-clustering_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.cluster import KMeans
```

## Exercise 1: Assign to nearest center

Five points and two centers. Compute each point's distance to each center with np.linalg.norm, then pick the nearest center with argmin. Print the cluster label of every point.

**Starter code**

```python
ex1_points = np.array([[1.0, 1.0], [1.5, 2.0], [8.0, 8.0], [9.0, 7.5], [2.0, 1.0]])
ex1_centers = np.array([[1.0, 1.0], [9.0, 8.0]])
# TODO: ex1_dist = np.linalg.norm(ex1_points[:, None, :] - ex1_centers[None, :, :], axis=2)
# TODO: ex1_labels = ex1_dist.argmin(axis=1)
# print("labels:", ex1_labels.tolist())
```

**Expected output**

```text
labels: [0, 0, 1, 1, 0]
```

## Exercise 2: Move the centers

Now do the update step. Using the five points and their labels from exercise 1, move each center to the mean of the points in its cluster. Print the new centers rounded to 2 places.

**Starter code**

```python
# Uses ex1_points and ex1_labels from exercise 1 (finish that first)
# TODO: ex2_centers = np.array([ex1_points[ex1_labels == ex2_k].mean(axis=0)
#                               for ex2_k in range(2)])
# print("new centers:")
# print(ex2_centers.round(2))
```

**Expected output**

```text
new centers:
[[1.5  1.33]
 [8.5  7.75]]
```

## Exercise 3: Find K with the elbow

Twelve points form three corners. Fit KMeans with 3 clusters and print the sorted cluster sizes. Then print the inertia, rounded to 1 place, for K from 1 to 4. Where is the elbow?

**Starter code**

```python
ex3_X = np.array([[1, 2], [1.5, 1.8], [1, 0.6], [2, 1.5], [8, 8], [9, 9.5], [8.5, 9],
                  [9, 8], [1, 9], [1.5, 8.5], [2, 9.5], [0.5, 8]], dtype=float)
# TODO: ex3_km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(ex3_X)
# print("cluster sizes:", sorted(np.bincount(ex3_km.labels_).tolist()))
# TODO: for K in 1..4, print K and round(float(KMeans(K, n_init=10, random_state=0)
#       .fit(ex3_X).inertia_), 1)
```

**Expected output**

```text
cluster sizes: [4, 4, 4]
1 288.1
2 112.6
3 6.7
4 5.1
```

---

## Solutions

### Exercise 1: Assign to nearest center

```python
ex1_points = np.array([[1.0, 1.0], [1.5, 2.0], [8.0, 8.0], [9.0, 7.5], [2.0, 1.0]])
ex1_centers = np.array([[1.0, 1.0], [9.0, 8.0]])
ex1_dist = np.linalg.norm(ex1_points[:, None, :] - ex1_centers[None, :, :], axis=2)
ex1_labels = ex1_dist.argmin(axis=1)
print("labels:", ex1_labels.tolist())
```

### Exercise 2: Move the centers

```python
ex2_centers = np.array([ex1_points[ex1_labels == ex2_k].mean(axis=0)
                        for ex2_k in range(2)])
print("new centers:")
print(ex2_centers.round(2))
```

### Exercise 3: Find K with the elbow

```python
ex3_X = np.array([[1, 2], [1.5, 1.8], [1, 0.6], [2, 1.5], [8, 8], [9, 9.5], [8.5, 9],
                  [9, 8], [1, 9], [1.5, 8.5], [2, 9.5], [0.5, 8]], dtype=float)
ex3_km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(ex3_X)
print("cluster sizes:", sorted(np.bincount(ex3_km.labels_).tolist()))
for ex3_k in [1, 2, 3, 4]:
    print(ex3_k, round(float(KMeans(ex3_k, n_init=10, random_state=0).fit(ex3_X).inertia_), 1))
```
