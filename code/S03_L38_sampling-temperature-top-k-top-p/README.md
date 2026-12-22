# Lab for Lecture 38: Sampling: temperature, top-k, top-p

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L38_sampling-temperature-top-k-top-p_lab_starter.py` (fill in the TODOs) and `S03_L38_sampling-temperature-top-k-top-p_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Turn the temperature dial

Write a softmax function. For the logits 2, 1 and 0, print the probabilities at temperatures 0.5, 1.0 and 2.0, rounded to 3 places. Watch the top token's share shrink as the temperature rises.

**Starter code**

```python
def softmax(z):
    # TODO: subtract z.max(), exponentiate, divide by the sum
    return np.ones_like(z) / len(z)

ex1_logits = np.array([2.0, 1.0, 0.0])
for ex1_T in (0.5, 1.0, 2.0):
    # TODO: divide the logits by ex1_T before softmax
    pass
    # print("T =", ex1_T, "->", softmax(ex1_logits / ex1_T).round(3))
```

**Expected output**

```text
T = 0.5 -> [0.867 0.117 0.016]
T = 1.0 -> [0.665 0.245 0.09 ]
T = 2.0 -> [0.506 0.307 0.186]
```

## Exercise 2: A top-k filter

Write a function top_k that keeps the k largest probabilities, sets the rest to zero and renormalizes. Turn the logits 1.5, 3, 0.5 and 2 into probabilities, print them, then print top_k with k of 2.

**Starter code**

```python
def top_k(p, k):
    # TODO: keep = positions of the k largest values (np.argsort)
    # TODO: copy those into an array of zeros and divide by its sum
    return p

ex2_p = softmax(np.array([1.5, 3.0, 0.5, 2.0]))
print("before:", ex2_p.round(3))
# TODO: print("top-k=2:", top_k(ex2_p, 2).round(3))
```

**Expected output**

```text
before: [0.133 0.598 0.049 0.22 ]
top-k=2: [0.    0.731 0.    0.269]
```

## Exercise 3: A top-p filter

Write a function top_p: sort from likeliest down, keep tokens until the running total reaches the threshold, then renormalize. Use the logits 2, 1, 0.5, 0 and minus 1 with a threshold of 0.8, and print how many tokens are kept.

**Starter code**

```python
def top_p(p, threshold):
    # TODO: order = np.argsort(p)[::-1]; cum = np.cumsum(p[order])
    # TODO: keep = order[:np.searchsorted(cum, threshold) + 1]
    # TODO: zero the rest and renormalize
    return p

ex3_p = softmax(np.array([2.0, 1.0, 0.5, 0.0, -1.0]))
print("probs:", ex3_p.round(3))
ex3_out = top_p(ex3_p, 0.8)
# TODO: print the number of kept tokens and ex3_out.round(3)
```

**Expected output**

```text
probs: [0.563 0.207 0.126 0.076 0.028]
kept: 3 tokens
top-p=0.8: [0.629 0.231 0.14  0.    0.   ]
```

---

## Solutions

### Exercise 1: Turn the temperature dial

```python
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

ex1_logits = np.array([2.0, 1.0, 0.0])
for ex1_T in (0.5, 1.0, 2.0):
    print("T =", ex1_T, "->", softmax(ex1_logits / ex1_T).round(3))
```

### Exercise 2: A top-k filter

```python
def top_k(p, k):
    keep = np.argsort(p)[-k:]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()

ex2_p = softmax(np.array([1.5, 3.0, 0.5, 2.0]))
print("before:", ex2_p.round(3))
print("top-k=2:", top_k(ex2_p, 2).round(3))
```

### Exercise 3: A top-p filter

```python
def top_p(p, threshold):
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    keep = order[:np.searchsorted(cum, threshold) + 1]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()

ex3_p = softmax(np.array([2.0, 1.0, 0.5, 0.0, -1.0]))
print("probs:", ex3_p.round(3))
ex3_out = top_p(ex3_p, 0.8)
print("kept:", int((ex3_out > 0).sum()), "tokens")
print("top-p=0.8:", ex3_out.round(3))
```
