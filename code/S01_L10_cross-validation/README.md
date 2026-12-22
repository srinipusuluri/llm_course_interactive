# Lab for Lecture 10: Cross-validation

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L10_cross-validation_lab_starter.py` (fill in the TODOs) and `S01_L10_cross-validation_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
```

## Exercise 1: See the folds

Six samples, numbered 0 to 5. Use KFold with 3 splits and print, for each fold, which sample numbers go to training and which go to testing.

**Starter code**

```python
ex1_X = np.arange(6).reshape(-1, 1)
# TODO: loop over KFold(n_splits=3).split(ex1_X) with enumerate(..., 1)
#       and print the fold number, train indices and test indices as lists
```

**Expected output**

```text
fold 1 train: [2, 3, 4, 5] test: [0, 1]
fold 2 train: [0, 1, 4, 5] test: [2, 3]
fold 3 train: [0, 1, 2, 3] test: [4, 5]
```

## Exercise 2: Score with 3 folds

Twelve students, one feature: hours studied, and a pass or fail label. Run cross_val_score with a logistic regression and 3 folds. Print the fold scores rounded to 3 places and their mean.

**Starter code**

```python
ex2_X = np.arange(1, 13, dtype=float).reshape(-1, 1)   # hours studied: 1 to 12
ex2_y = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1])  # 1 = passed
# TODO: ex2_scores = cross_val_score(LogisticRegression(), ex2_X, ex2_y, cv=3)
# print("fold scores:", ex2_scores.round(3))
# print("mean:", round(float(ex2_scores.mean()), 3))
```

**Expected output**

```text
fold scores: [0.75 1.   0.5 ]
mean: 0.75
```

## Exercise 3: Pick the best model

Make a dataset with make_classification, 100 samples, 4 features, random_state 0. Compare logistic regression, a decision tree and k nearest neighbors with 5-fold cross-validation. Print each mean and standard deviation, then the winner.

**Starter code**

```python
ex3_X, ex3_y = make_classification(n_samples=100, n_features=4, random_state=0)
ex3_models = [("logistic", LogisticRegression()),
              ("tree", DecisionTreeClassifier(random_state=0)),
              ("knn", KNeighborsClassifier())]
ex3_means = {}
for ex3_name, ex3_model in ex3_models:
    # TODO: ex3_s = cross_val_score(ex3_model, ex3_X, ex3_y, cv=5)
    # TODO: store ex3_s.mean() in ex3_means and print name, mean and std
    pass
# TODO: print the name with the highest mean
```

**Expected output**

```text
logistic  mean=0.910 std=0.073
tree      mean=0.860 std=0.080
knn       mean=0.930 std=0.068
best: knn
```

---

## Solutions

### Exercise 1: See the folds

```python
ex1_X = np.arange(6).reshape(-1, 1)
for ex1_fold, (ex1_train, ex1_test) in enumerate(KFold(n_splits=3).split(ex1_X), 1):
    print("fold", ex1_fold, "train:", ex1_train.tolist(), "test:", ex1_test.tolist())
```

### Exercise 2: Score with 3 folds

```python
ex2_X = np.arange(1, 13, dtype=float).reshape(-1, 1)   # hours studied: 1 to 12
ex2_y = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1])  # 1 = passed
ex2_scores = cross_val_score(LogisticRegression(), ex2_X, ex2_y, cv=3)
print("fold scores:", ex2_scores.round(3))
print("mean:", round(float(ex2_scores.mean()), 3))
```

### Exercise 3: Pick the best model

```python
ex3_X, ex3_y = make_classification(n_samples=100, n_features=4, random_state=0)
ex3_models = [("logistic", LogisticRegression()),
              ("tree", DecisionTreeClassifier(random_state=0)),
              ("knn", KNeighborsClassifier())]
ex3_means = {}
for ex3_name, ex3_model in ex3_models:
    ex3_s = cross_val_score(ex3_model, ex3_X, ex3_y, cv=5)
    ex3_means[ex3_name] = float(ex3_s.mean())
    print(f"{ex3_name:9} mean={ex3_s.mean():.3f} std={ex3_s.std():.3f}")
print("best:", max(ex3_means, key=ex3_means.get))
```
