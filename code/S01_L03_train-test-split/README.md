# Lab for Lecture 3: Train / test split

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L03_train-test-split_lab_starter.py` (fill in the TODOs) and `S01_L03_train-test-split_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.model_selection import train_test_split
```

## Exercise 1: Your first split

You have 10 samples with 2 features each. Split them with a test size of 0.3 and random state 0, then print the shape of the training features and the test features.

**Starter code**

```python
ex1_X = np.arange(20).reshape(10, 2)
ex1_y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
# TODO: split with test_size=0.3, random_state=0
# TODO: print the shapes of the train and test features
# print("train:", ex1_X_train.shape, "test:", ex1_X_test.shape)
```

**Expected output**

```text
train: (7, 2) test: (3, 2)
```

## Exercise 2: Keep the class ratio

This dataset has 8 samples of class 0 and 4 of class 1. Split it with a test size of 0.25, random state 1 and stratify set to the labels. Count each class in both parts with np.bincount.

**Starter code**

```python
ex2_X = np.arange(24).reshape(12, 2)
ex2_y = np.array([0] * 8 + [1] * 4)
# TODO: split with test_size=0.25, random_state=1, stratify=ex2_y
# TODO: print np.bincount of the train labels and the test labels
# print("train counts:", np.bincount(ex2_y_train).tolist())
# print("test counts :", np.bincount(ex2_y_test).tolist())
```

**Expected output**

```text
train counts: [6, 3]
test counts : [2, 1]
```

## Exercise 3: Same seed, same split

Split the row numbers 0 to 19 with a test size of 0.25 three times, using random states 7, 7 and 8. Print the sorted test rows each time, and check that the same random state gives the same split.

**Starter code**

```python
ex3_rows = np.arange(20)
for ex3_seed in (7, 7, 8):
    # TODO: split ex3_rows with test_size=0.25, random_state=ex3_seed
    # TODO: print the seed and the sorted test rows as a list
    pass
```

**Expected output**

```text
seed 7 test rows: [1, 2, 5, 11, 17]
seed 7 test rows: [1, 2, 5, 11, 17]
seed 8 test rows: [6, 7, 11, 15, 18]
```

---

## Solutions

### Exercise 1: Your first split

```python
ex1_X = np.arange(20).reshape(10, 2)
ex1_y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
ex1_X_train, ex1_X_test, ex1_y_train, ex1_y_test = train_test_split(
    ex1_X, ex1_y, test_size=0.3, random_state=0)
print("train:", ex1_X_train.shape, "test:", ex1_X_test.shape)
```

### Exercise 2: Keep the class ratio

```python
ex2_X = np.arange(24).reshape(12, 2)
ex2_y = np.array([0] * 8 + [1] * 4)
ex2_X_train, ex2_X_test, ex2_y_train, ex2_y_test = train_test_split(
    ex2_X, ex2_y, test_size=0.25, random_state=1, stratify=ex2_y)
print("train counts:", np.bincount(ex2_y_train).tolist())
print("test counts :", np.bincount(ex2_y_test).tolist())
```

### Exercise 3: Same seed, same split

```python
ex3_rows = np.arange(20)
for ex3_seed in (7, 7, 8):
    ex3_train, ex3_test = train_test_split(
        ex3_rows, test_size=0.25, random_state=ex3_seed)
    print("seed", ex3_seed, "test rows:", sorted(ex3_test.tolist()))
```
