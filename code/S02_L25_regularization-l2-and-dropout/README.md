# Lab for Lecture 25: Regularization: L2 & dropout

Section 2: Deep Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S02_L25_regularization-l2-and-dropout_lab_starter.py` (fill in the TODOs) and `S02_L25_regularization-l2-and-dropout_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Penalty and total loss

The weights are 1.5, -0.5 and 2.0, and lambda is 0.1. Compute the L2 penalty and add it to a data loss of 0.4. Print the penalty and the total loss, each rounded to 4 places.

**Starter code**

```python
ex1_w = np.array([1.5, -0.5, 2.0])
ex1_lam = 0.1
ex1_data_loss = 0.4
# TODO: ex1_penalty = ex1_lam * sum of squared weights
# print("L2 penalty:", round(float(ex1_penalty), 4))
# print("total loss:", round(float(ex1_data_loss + ex1_penalty), 4))
```

**Expected output**

```text
L2 penalty: 0.65
total loss: 1.05
```

## Exercise 2: Weight decay shrinks w

The gradient of the L2 penalty is 2 times lambda times w. With weights 3, -2 and 0.5, lambda 0.5 and learning rate 0.1, take 3 gradient steps on the penalty alone and print the weights after each step.

**Starter code**

```python
ex2_w = np.array([3.0, -2.0, 0.5])
ex2_lr, ex2_lam = 0.1, 0.5
for ex2_step in range(1, 4):
    # TODO: ex2_w = ex2_w - ex2_lr * (2 * ex2_lam * ex2_w)
    print(f"step {ex2_step}:", ex2_w.round(3))
```

**Expected output**

```text
step 1: [ 2.7  -1.8   0.45]
step 2: [ 2.43  -1.62   0.405]
step 3: [ 2.187 -1.458  0.365]
```

## Exercise 3: Your own dropout

Write dropout, taking activations h, a drop rate and a random generator. Keep each value with chance 1 minus the drop rate and divide the survivors by that keep chance. Use 10000 ones and a drop rate of 0.2.

**Starter code**

```python
def dropout(h, drop, rng):
    keep = 1 - drop
    # TODO: mask = (rng.random(h.shape) < keep) / keep, then return h * mask
    return h

ex3_rng = np.random.default_rng(1)
ex3_h = np.ones(10000)
ex3_out = dropout(ex3_h, 0.2, ex3_rng)
print("fraction zeroed:", round(float(np.mean(ex3_out == 0)), 3))
print("survivor value :", float(ex3_out.max()))
print("mean activation:", round(float(ex3_out.mean()), 3))
```

**Expected output**

```text
fraction zeroed: 0.202
survivor value : 1.25
mean activation: 0.997
```

---

## Solutions

### Exercise 1: Penalty and total loss

```python
ex1_w = np.array([1.5, -0.5, 2.0])
ex1_lam = 0.1
ex1_data_loss = 0.4
ex1_penalty = ex1_lam * np.sum(ex1_w ** 2)
print("L2 penalty:", round(float(ex1_penalty), 4))
print("total loss:", round(float(ex1_data_loss + ex1_penalty), 4))
```

### Exercise 2: Weight decay shrinks w

```python
ex2_w = np.array([3.0, -2.0, 0.5])
ex2_lr, ex2_lam = 0.1, 0.5
for ex2_step in range(1, 4):
    ex2_w = ex2_w - ex2_lr * (2 * ex2_lam * ex2_w)
    print(f"step {ex2_step}:", ex2_w.round(3))
```

### Exercise 3: Your own dropout

```python
def dropout(h, drop, rng):
    keep = 1 - drop
    mask = (rng.random(h.shape) < keep) / keep
    return h * mask

ex3_rng = np.random.default_rng(1)
ex3_h = np.ones(10000)
ex3_out = dropout(ex3_h, 0.2, ex3_rng)
print("fraction zeroed:", round(float(np.mean(ex3_out == 0)), 3))
print("survivor value :", float(ex3_out.max()))
print("mean activation:", round(float(ex3_out.mean()), 3))
```
