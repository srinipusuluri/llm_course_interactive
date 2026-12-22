# Lab for Lecture 9: Overfitting vs underfitting

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L09_overfitting-vs-underfitting_lab_starter.py` (fill in the TODOs) and `S01_L09_overfitting-vs-underfitting_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
```

## Exercise 1: A tree that memorizes

Make 200 moons with noise 0.3 and random state 0, and split off 30 percent for testing with random state 0. Fit a tree with no depth limit and print its train and test accuracy, and its depth.

**Starter code**

```python
ex1_X, ex1_y = make_moons(n_samples=200, noise=0.3, random_state=0)
ex1_Xtr, ex1_Xte, ex1_ytr, ex1_yte = train_test_split(
    ex1_X, ex1_y, test_size=0.3, random_state=0)
# TODO: ex1_tree = DecisionTreeClassifier(random_state=0).fit(...)
# TODO: print train and test accuracy rounded to 2 places
# TODO: print("depth:", ex1_tree.get_depth())
```

**Expected output**

```text
train: 1.0 test: 0.85
depth: 10
```

## Exercise 2: Watch the gap

Using the same split, loop over the depths 1, 2, 4, 8 and None. For each one, fit a tree and print the train accuracy, the test accuracy and the gap between them, all to 2 decimal places.

**Starter code**

```python
for ex2_depth in [1, 2, 4, 8, None]:
    # TODO: fit a tree with max_depth=ex2_depth, random_state=0
    # TODO: ex2_tr = train accuracy, ex2_te = test accuracy
    # print(f"depth={str(ex2_depth):4} train={ex2_tr:.2f} test={ex2_te:.2f} "
    #       f"gap={ex2_tr - ex2_te:.2f}")
    pass
```

**Expected output**

```text
depth=1    train=0.81 test=0.83 gap=-0.02
depth=2    train=0.89 test=0.87 gap=0.02
depth=4    train=0.91 test=0.85 gap=0.06
depth=8    train=0.97 test=0.87 gap=0.10
depth=None train=1.00 test=0.85 gap=0.15
```

## Exercise 3: Diagnose the fit

Write a function diagnose that takes a train and a test score. Return overfitting if train minus test is more than 0.1, underfitting if train is below 0.85, and good fit otherwise. Print the diagnosis for depths 1, 3 and None.

**Starter code**

```python
def diagnose(train, test):
    # TODO: return "overfitting", "underfitting" or "good fit"
    return "?"

for ex3_depth in [1, 3, None]:
    # TODO: fit a tree with max_depth=ex3_depth, random_state=0
    # TODO: print(f"depth={str(ex3_depth):4}", diagnose(train_acc, test_acc))
    pass
```

**Expected output**

```text
depth=1    underfitting
depth=3    good fit
depth=None overfitting
```

---

## Solutions

### Exercise 1: A tree that memorizes

```python
ex1_X, ex1_y = make_moons(n_samples=200, noise=0.3, random_state=0)
ex1_Xtr, ex1_Xte, ex1_ytr, ex1_yte = train_test_split(
    ex1_X, ex1_y, test_size=0.3, random_state=0)
ex1_tree = DecisionTreeClassifier(random_state=0).fit(ex1_Xtr, ex1_ytr)
print("train:", round(float(ex1_tree.score(ex1_Xtr, ex1_ytr)), 2),
      "test:", round(float(ex1_tree.score(ex1_Xte, ex1_yte)), 2))
print("depth:", ex1_tree.get_depth())
```

### Exercise 2: Watch the gap

```python
for ex2_depth in [1, 2, 4, 8, None]:
    ex2_t = DecisionTreeClassifier(max_depth=ex2_depth, random_state=0)
    ex2_t.fit(ex1_Xtr, ex1_ytr)
    ex2_tr = ex2_t.score(ex1_Xtr, ex1_ytr)
    ex2_te = ex2_t.score(ex1_Xte, ex1_yte)
    print(f"depth={str(ex2_depth):4} train={ex2_tr:.2f} test={ex2_te:.2f} "
          f"gap={ex2_tr - ex2_te:.2f}")
```

### Exercise 3: Diagnose the fit

```python
def diagnose(train, test):
    if train - test > 0.1:
        return "overfitting"
    if train < 0.85:
        return "underfitting"
    return "good fit"

for ex3_depth in [1, 3, None]:
    ex3_t = DecisionTreeClassifier(max_depth=ex3_depth, random_state=0)
    ex3_t.fit(ex1_Xtr, ex1_ytr)
    print(f"depth={str(ex3_depth):4}",
          diagnose(ex3_t.score(ex1_Xtr, ex1_ytr), ex3_t.score(ex1_Xte, ex1_yte)))
```
