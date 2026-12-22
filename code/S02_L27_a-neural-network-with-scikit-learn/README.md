# Lab for Lecture 27: A neural network with scikit-learn

Section 2: Deep Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S02_L27_a-neural-network-with-scikit-learn_lab_starter.py` (fill in the TODOs) and `S02_L27_a-neural-network-with-scikit-learn_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
from sklearn.datasets import load_digits, make_circles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
```

## Exercise 1: Know your data

Load the digits, split them with a test size of 0.25 and random state 0, and print the shapes of all the data, the training set and the test set.

**Starter code**

```python
ex1_X, ex1_y = load_digits(return_X_y=True)
# TODO: ex1_Xtr, ex1_Xte, ex1_ytr, ex1_yte = train_test_split(...)
print("all data :", ex1_X.shape)
# print("train    :", ex1_Xtr.shape)
# print("test     :", ex1_Xte.shape)
```

**Expected output**

```text
all data : (1797, 64)
train    : (1347, 64)
test     : (450, 64)
```

## Exercise 2: When a line isn't enough

make_circles gives two rings, one inside the other. Scale the data, then compare logistic regression, a straight line, with an MLP with 16 hidden neurons. Print both test accuracies.

**Starter code**

```python
ex2_X, ex2_y = make_circles(n_samples=400, noise=0.1, factor=0.5, random_state=0)
ex2_Xtr, ex2_Xte, ex2_ytr, ex2_yte = train_test_split(
    ex2_X, ex2_y, test_size=0.25, random_state=0)
ex2_sc = StandardScaler().fit(ex2_Xtr)
ex2_lin = LogisticRegression().fit(ex2_sc.transform(ex2_Xtr), ex2_ytr)
print("logistic regression:", round(ex2_lin.score(ex2_sc.transform(ex2_Xte), ex2_yte), 3))
# TODO: ex2_mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0)
# TODO: fit it on the scaled training data and print its test accuracy
```

**Expected output**

```text
logistic regression: 0.38
MLP, 16 hidden     : 1.0
```

## Exercise 3: Two hidden layers

Train an MLP with hidden layers of 32 and 16 neurons on the scaled digits from exercise 1, with max iter 500 and random state 0. Print the shape of each weight matrix in coefs_ and the test accuracy.

**Starter code**

```python
ex3_sc = StandardScaler().fit(ex1_X)  # TODO: fit on the training set instead
# TODO: ex3_mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=0)
# TODO: fit it on ex3_sc.transform(ex1_Xtr) and ex1_ytr
# print("weight shapes:", [ex3_w.shape for ex3_w in ex3_mlp.coefs_])
# print("test accuracy:", round(ex3_mlp.score(ex3_sc.transform(ex1_Xte), ex1_yte), 3))
```

**Expected output**

```text
weight shapes: [(64, 32), (32, 16), (16, 10)]
test accuracy: 0.964
```

---

## Solutions

### Exercise 1: Know your data

```python
ex1_X, ex1_y = load_digits(return_X_y=True)
ex1_Xtr, ex1_Xte, ex1_ytr, ex1_yte = train_test_split(
    ex1_X, ex1_y, test_size=0.25, random_state=0)
print("all data :", ex1_X.shape)
print("train    :", ex1_Xtr.shape)
print("test     :", ex1_Xte.shape)
```

### Exercise 2: When a line isn't enough

```python
ex2_X, ex2_y = make_circles(n_samples=400, noise=0.1, factor=0.5, random_state=0)
ex2_Xtr, ex2_Xte, ex2_ytr, ex2_yte = train_test_split(
    ex2_X, ex2_y, test_size=0.25, random_state=0)
ex2_sc = StandardScaler().fit(ex2_Xtr)
ex2_lin = LogisticRegression().fit(ex2_sc.transform(ex2_Xtr), ex2_ytr)
print("logistic regression:", round(ex2_lin.score(ex2_sc.transform(ex2_Xte), ex2_yte), 3))
ex2_mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0)
ex2_mlp.fit(ex2_sc.transform(ex2_Xtr), ex2_ytr)
print("MLP, 16 hidden     :", round(ex2_mlp.score(ex2_sc.transform(ex2_Xte), ex2_yte), 3))
```

### Exercise 3: Two hidden layers

```python
ex3_sc = StandardScaler().fit(ex1_Xtr)
ex3_mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=0)
ex3_mlp.fit(ex3_sc.transform(ex1_Xtr), ex1_ytr)
print("weight shapes:", [ex3_w.shape for ex3_w in ex3_mlp.coefs_])
print("test accuracy:", round(ex3_mlp.score(ex3_sc.transform(ex1_Xte), ex1_yte), 3))
```
