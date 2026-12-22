# Lab for Lecture 22: Backpropagation: train a network on XOR

Section 2: Deep Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S02_L22_backpropagation-train-a-network-on-xor_lab_starter.py` (fill in the TODOs) and `S02_L22_backpropagation-train-a-network-on-xor_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Chain rule by hand

One sigmoid neuron: input 2, weight 0.5, bias 0, target 1, squared error loss. Compute p, then chain the derivatives: 2 times p minus y, times p times 1 minus p, times x. Print p and the gradient for w.

**Starter code**

```python
def sig(z):
    return 1 / (1 + np.exp(-z))

ex1_x, ex1_w, ex1_b, ex1_y = 2.0, 0.5, 0.0, 1.0
ex1_p = sig(ex1_w * ex1_x + ex1_b)
# TODO: ex1_dp = 2 * (ex1_p - ex1_y)          # loss -> p
# TODO: ex1_dz = ex1_dp * ex1_p * (1 - ex1_p)  # p -> z
# TODO: ex1_dw = ex1_dz * ex1_x                # z -> w
ex1_dw = 0.0  # replace with your result
print("p =", round(float(ex1_p), 4))
# print("dloss/dw =", round(float(ex1_dw), 4))
```

**Expected output**

```text
p = 0.7311
dloss/dw = -0.2115
```

## Exercise 2: Check it numerically

Nudge w up and down by a tiny epsilon, 1e-5, and divide the change in loss by 2 epsilon. This numeric gradient should match your backprop gradient from exercise 1. Print both.

**Starter code**

```python
def ex2_loss(w):
    return (sig(w * 2.0) - 1.0) ** 2

ex2_eps = 1e-5
# TODO: ex2_numeric = (ex2_loss(0.5 + eps) - ex2_loss(0.5 - eps)) / (2 * eps)
ex2_numeric = 0.0
print("numeric  dloss/dw =", round(float(ex2_numeric), 4))
print("backprop dloss/dw =", round(float(ex1_dw), 4))
```

**Expected output**

```text
numeric  dloss/dw = -0.2115
backprop dloss/dw = -0.2115
```

## Exercise 3: One neuron: AND vs XOR

Finish train_neuron: a single sigmoid neuron with no hidden layer, trained with backprop for 5000 epochs from zero weights. Train it on AND and on XOR and print its predictions. AND works; XOR gets stuck.

**Starter code**

```python
def train_neuron(X, y, epochs=5000, lr=1.0):
    w = np.zeros((2, 1)); b = np.zeros((1, 1))
    for _ in range(epochs):
        p = sig(X @ w + b)
        # TODO: dz = 2 * (p - y) / len(X) * p * (1 - p)
        # TODO: w -= lr * (X.T @ dz); b -= lr * dz.sum(0, keepdims=True)
    return sig(X @ w + b)

ex3_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
ex3_and = np.array([[0], [0], [0], [1]], float)
ex3_xor = np.array([[0], [1], [1], [0]], float)
print("AND:", train_neuron(ex3_X, ex3_and).round(2).ravel())
print("XOR:", train_neuron(ex3_X, ex3_xor).round(2).ravel())
```

**Expected output**

```text
AND: [0.   0.03 0.03 0.96]
XOR: [0.5 0.5 0.5 0.5]
```

---

## Solutions

### Exercise 1: Chain rule by hand

```python
def sig(z):
    return 1 / (1 + np.exp(-z))

ex1_x, ex1_w, ex1_b, ex1_y = 2.0, 0.5, 0.0, 1.0
ex1_p = sig(ex1_w * ex1_x + ex1_b)
ex1_dp = 2 * (ex1_p - ex1_y)
ex1_dz = ex1_dp * ex1_p * (1 - ex1_p)
ex1_dw = ex1_dz * ex1_x
print("p =", round(float(ex1_p), 4))
print("dloss/dw =", round(float(ex1_dw), 4))
```

### Exercise 2: Check it numerically

```python
def ex2_loss(w):
    return (sig(w * 2.0) - 1.0) ** 2

ex2_eps = 1e-5
ex2_numeric = (ex2_loss(0.5 + ex2_eps) - ex2_loss(0.5 - ex2_eps)) / (2 * ex2_eps)
print("numeric  dloss/dw =", round(float(ex2_numeric), 4))
print("backprop dloss/dw =", round(float(ex1_dw), 4))
```

### Exercise 3: One neuron: AND vs XOR

```python
def train_neuron(X, y, epochs=5000, lr=1.0):
    w = np.zeros((2, 1)); b = np.zeros((1, 1))
    for _ in range(epochs):
        p = sig(X @ w + b)
        dz = 2 * (p - y) / len(X) * p * (1 - p)
        w -= lr * (X.T @ dz); b -= lr * dz.sum(0, keepdims=True)
    return sig(X @ w + b)

ex3_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
ex3_and = np.array([[0], [0], [0], [1]], float)
ex3_xor = np.array([[0], [1], [1], [0]], float)
print("AND:", train_neuron(ex3_X, ex3_and).round(2).ravel())
print("XOR:", train_neuron(ex3_X, ex3_xor).round(2).ravel())
```
