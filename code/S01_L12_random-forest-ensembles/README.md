# Lab for Lecture 12: Random forest (ensembles)

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L12_random-forest-ensembles_lab_starter.py` (fill in the TODOs) and `S01_L12_random-forest-ensembles_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.datasets import make_classification, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
```

## Exercise 1: A majority vote

Five trees each vote a class for three samples, one row per sample. For each row, find the most common vote with np.bincount and argmax, and print it.

**Starter code**

```python
ex1_votes = np.array([[0, 1, 1, 1, 0], [2, 2, 1, 2, 2], [0, 0, 1, 0, 2]])
for ex1_row in ex1_votes:
    # TODO: ex1_winner = int(np.bincount(ex1_row).argmax())
    # print(ex1_row.tolist(), "-> majority:", ex1_winner)
    pass
```

**Expected output**

```text
[0, 1, 1, 1, 0] -> majority: 1
[2, 2, 1, 2, 2] -> majority: 2
[0, 0, 1, 0, 2] -> majority: 0
```

## Exercise 2: One tree versus a forest

Make 300 noisy two moons points with noise 0.3 and random_state 0, and split 70 30 with random_state 0. Train one decision tree and a forest of 100 trees, and print both test accuracies.

**Starter code**

```python
ex2_X, ex2_y = make_moons(n_samples=300, noise=0.3, random_state=0)
ex2_Xtr, ex2_Xte, ex2_ytr, ex2_yte = train_test_split(
    ex2_X, ex2_y, test_size=0.3, random_state=0)
# TODO: ex2_tree = DecisionTreeClassifier(random_state=0).fit(...)
# TODO: ex2_rf = RandomForestClassifier(n_estimators=100, random_state=0).fit(...)
# print("one tree :", round(ex2_tree.score(ex2_Xte, ex2_yte), 3))
# print("forest   :", round(ex2_rf.score(ex2_Xte, ex2_yte), 3))
```

**Expected output**

```text
one tree : 0.844
forest   : 0.933
```

## Exercise 3: Find the useful features

In this data only features f0 and f1 carry signal; f2 to f4 are noise. Train a forest of 50 trees, print how many trees it holds, then the top two features with importances rounded to 3 places.

**Starter code**

```python
ex3_X, ex3_y = make_classification(n_samples=200, n_features=5, n_informative=2,
                                   n_redundant=0, shuffle=False, random_state=1)
ex3_names = ["f0", "f1", "f2", "f3", "f4"]
# TODO: ex3_rf = RandomForestClassifier(n_estimators=50, random_state=0).fit(ex3_X, ex3_y)
# TODO: print("trees in forest:", len(ex3_rf.estimators_))
# TODO: sort zip(importances, names) from biggest, print the top 2 names and values
```

**Expected output**

```text
trees in forest: 50
f1 0.636
f0 0.156
```

---

## Solutions

### Exercise 1: A majority vote

```python
ex1_votes = np.array([[0, 1, 1, 1, 0], [2, 2, 1, 2, 2], [0, 0, 1, 0, 2]])
for ex1_row in ex1_votes:
    ex1_winner = int(np.bincount(ex1_row).argmax())
    print(ex1_row.tolist(), "-> majority:", ex1_winner)
```

### Exercise 2: One tree versus a forest

```python
ex2_X, ex2_y = make_moons(n_samples=300, noise=0.3, random_state=0)
ex2_Xtr, ex2_Xte, ex2_ytr, ex2_yte = train_test_split(
    ex2_X, ex2_y, test_size=0.3, random_state=0)
ex2_tree = DecisionTreeClassifier(random_state=0).fit(ex2_Xtr, ex2_ytr)
ex2_rf = RandomForestClassifier(n_estimators=100, random_state=0).fit(ex2_Xtr, ex2_ytr)
print("one tree :", round(ex2_tree.score(ex2_Xte, ex2_yte), 3))
print("forest   :", round(ex2_rf.score(ex2_Xte, ex2_yte), 3))
```

### Exercise 3: Find the useful features

```python
ex3_X, ex3_y = make_classification(n_samples=200, n_features=5, n_informative=2,
                                   n_redundant=0, shuffle=False, random_state=1)
ex3_names = ["f0", "f1", "f2", "f3", "f4"]
ex3_rf = RandomForestClassifier(n_estimators=50, random_state=0).fit(ex3_X, ex3_y)
print("trees in forest:", len(ex3_rf.estimators_))
ex3_top = sorted(zip(ex3_rf.feature_importances_, ex3_names), reverse=True)[:2]
for ex3_imp, ex3_name in ex3_top:
    print(ex3_name, round(float(ex3_imp), 3))
```
