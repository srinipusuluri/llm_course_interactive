# Lab for Lecture 14: Hyperparameter search

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L14_hyperparameter-search_lab_starter.py` (fill in the TODOs) and `S01_L14_hyperparameter-search_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
```

## Exercise 1: Search by hand

Make 120 samples with make_classification, 4 features, random_state 0. For tree depths 1, 2, 3 and 5, print the mean 5-fold cross-validation score rounded to 3 places. Which depth wins?

**Starter code**

```python
ex1_X, ex1_y = make_classification(n_samples=120, n_features=4, random_state=0)
for ex1_depth in [1, 2, 3, 5]:
    # TODO: ex1_s = cross_val_score(DecisionTreeClassifier(max_depth=ex1_depth,
    #                       random_state=0), ex1_X, ex1_y, cv=5)
    # print("max_depth", ex1_depth, "-> mean CV", round(float(ex1_s.mean()), 3))
    pass
```

**Expected output**

```text
max_depth 1 -> mean CV 0.925
max_depth 2 -> mean CV 0.942
max_depth 3 -> mean CV 0.917
max_depth 5 -> mean CV 0.925
```

## Exercise 2: Let GridSearchCV do it

On the same data, use GridSearchCV with k nearest neighbors, trying 1, 3, 5, 7, 9 and 11 neighbors with 5 folds. Print the best params and the best score rounded to 3 places.

**Starter code**

```python
# TODO: ex2_grid = GridSearchCV(KNeighborsClassifier(),
#           {"n_neighbors": [1, 3, 5, 7, 9, 11]}, cv=5)
# TODO: fit it on ex1_X, ex1_y
# print("best params:", ex2_grid.best_params_)
# print("best CV score:", round(float(ex2_grid.best_score_), 3))
```

**Expected output**

```text
best params: {'n_neighbors': 3}
best CV score: 0.95
```

## Exercise 3: Tune, then test once

Split the data 75 25 with random_state 0. Grid search a tree on the training part only, trying depths 1, 2 and 3 and min samples per leaf 1 and 5. Print how many settings were tried, the best params, and the test accuracy.

**Starter code**

```python
ex3_Xtr, ex3_Xte, ex3_ytr, ex3_yte = train_test_split(
    ex1_X, ex1_y, test_size=0.25, random_state=0)
ex3_params = {"max_depth": [1, 2, 3], "min_samples_leaf": [1, 5]}
# TODO: ex3_grid = GridSearchCV(DecisionTreeClassifier(random_state=0), ex3_params, cv=5)
# TODO: fit it on the TRAINING data only
# print("settings tried:", len(ex3_grid.cv_results_["params"]))
# print("best params:", ex3_grid.best_params_)
# print("test accuracy:", round(float(ex3_grid.score(ex3_Xte, ex3_yte)), 3))
```

**Expected output**

```text
settings tried: 6
best params: {'max_depth': 2, 'min_samples_leaf': 1}
test accuracy: 1.0
```

---

## Solutions

### Exercise 1: Search by hand

```python
ex1_X, ex1_y = make_classification(n_samples=120, n_features=4, random_state=0)
for ex1_depth in [1, 2, 3, 5]:
    ex1_s = cross_val_score(DecisionTreeClassifier(max_depth=ex1_depth,
                            random_state=0), ex1_X, ex1_y, cv=5)
    print("max_depth", ex1_depth, "-> mean CV", round(float(ex1_s.mean()), 3))
```

### Exercise 2: Let GridSearchCV do it

```python
ex2_grid = GridSearchCV(KNeighborsClassifier(),
                        {"n_neighbors": [1, 3, 5, 7, 9, 11]}, cv=5)
ex2_grid.fit(ex1_X, ex1_y)
print("best params:", ex2_grid.best_params_)
print("best CV score:", round(float(ex2_grid.best_score_), 3))
```

### Exercise 3: Tune, then test once

```python
ex3_Xtr, ex3_Xte, ex3_ytr, ex3_yte = train_test_split(
    ex1_X, ex1_y, test_size=0.25, random_state=0)
ex3_params = {"max_depth": [1, 2, 3], "min_samples_leaf": [1, 5]}
ex3_grid = GridSearchCV(DecisionTreeClassifier(random_state=0), ex3_params, cv=5)
ex3_grid.fit(ex3_Xtr, ex3_ytr)
print("settings tried:", len(ex3_grid.cv_results_["params"]))
print("best params:", ex3_grid.best_params_)
print("test accuracy:", round(float(ex3_grid.score(ex3_Xte, ex3_yte)), 3))
```
