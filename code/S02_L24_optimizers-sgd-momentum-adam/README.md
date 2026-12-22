# Lab for Lecture 24: Optimizers: SGD, momentum, Adam

Section 2: Deep Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S02_L24_optimizers-sgd-momentum-adam_lab_starter.py` (fill in the TODOs) and `S02_L24_optimizers-sgd-momentum-adam_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Momentum by hand

Minimize w squared, whose gradient is 2 w, starting at w of 4 with velocity 0. Each step: v becomes 0.9 v plus the gradient, then w moves down by 0.1 times v. Print v and w after each of 3 steps.

**Starter code**

```python
ex1_w, ex1_v = 4.0, 0.0
for ex1_t in range(1, 4):
    ex1_g = 2 * ex1_w
    # TODO: update ex1_v, then ex1_w
    # print(f"step {ex1_t}: v={ex1_v:.3f}  w={ex1_w:.3f}")
```

**Expected output**

```text
step 1: v=8.000  w=3.200
step 2: v=13.600  w=1.840
step 3: v=15.920  w=0.248
```

## Exercise 2: SGD vs momentum

A shallow bowl has gradient 0.1 w. From w of 10, run 50 steps of plain SGD and 50 steps of momentum, both with learning rate 0.1. Print how far each ends from the minimum at 0.

**Starter code**

```python
def ex2_run(use_momentum, steps=50):
    w, v = 10.0, 0.0
    for _ in range(steps):
        g = 0.1 * w
        # TODO: if use_momentum: v = 0.9 * v + g; w = w - 0.1 * v
        # TODO: else: w = w - 0.1 * g
    return w

print("sgd      distance from 0:", round(abs(ex2_run(False)), 3))
print("momentum distance from 0:", round(abs(ex2_run(True)), 3))
```

**Expected output**

```text
sgd      distance from 0: 6.05
momentum distance from 0: 0.585
```

## Exercise 3: Adam's step size

Write adam_first_step, taking a gradient g, that does Adam's first update with learning rate 0.1, including the bias correction. Compare its step with plain SGD's for a huge gradient, 2000, and a tiny one, 0.002.

**Starter code**

```python
def adam_first_step(g, lr=0.1):
    # TODO: m = 0.1 * g;  s = 0.001 * g ** 2   (from zero)
    # TODO: m_hat = m / (1 - 0.9);  s_hat = s / (1 - 0.999)
    # TODO: return lr * m_hat / (np.sqrt(s_hat) + 1e-8)
    return 0.0

for ex3_g in (2000.0, 0.002):
    print(f"gradient {ex3_g}: sgd step {0.1 * ex3_g:.4f}  adam step {adam_first_step(ex3_g):.4f}")
```

**Expected output**

```text
gradient 2000.0: sgd step 200.0000  adam step 0.1000
gradient 0.002: sgd step 0.0002  adam step 0.1000
```

---

## Solutions

### Exercise 1: Momentum by hand

```python
ex1_w, ex1_v = 4.0, 0.0
for ex1_t in range(1, 4):
    ex1_g = 2 * ex1_w
    ex1_v = 0.9 * ex1_v + ex1_g
    ex1_w = ex1_w - 0.1 * ex1_v
    print(f"step {ex1_t}: v={ex1_v:.3f}  w={ex1_w:.3f}")
```

### Exercise 2: SGD vs momentum

```python
def ex2_run(use_momentum, steps=50):
    w, v = 10.0, 0.0
    for _ in range(steps):
        g = 0.1 * w
        if use_momentum:
            v = 0.9 * v + g
            w = w - 0.1 * v
        else:
            w = w - 0.1 * g
    return w

print("sgd      distance from 0:", round(abs(ex2_run(False)), 3))
print("momentum distance from 0:", round(abs(ex2_run(True)), 3))
```

### Exercise 3: Adam's step size

```python
def adam_first_step(g, lr=0.1):
    m = 0.1 * g
    s = 0.001 * g ** 2
    m_hat = m / (1 - 0.9)
    s_hat = s / (1 - 0.999)
    return lr * m_hat / (np.sqrt(s_hat) + 1e-8)

for ex3_g in (2000.0, 0.002):
    print(f"gradient {ex3_g}: sgd step {0.1 * ex3_g:.4f}  adam step {adam_first_step(ex3_g):.4f}")
```
