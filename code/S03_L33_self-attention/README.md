# Lab for Lecture 33: Self-attention

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L33_self-attention_lab_starter.py` (fill in the TODOs) and `S03_L33_self-attention_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Softmax a row

Write softmax_rows, which subtracts the maximum of each row, takes the exponential and divides by the row sum. Apply it to the scores 2, 1 and point 1, then print the weights to 3 places and their sum.

**Starter code**

```python
def softmax_rows(s):
    # TODO: e = np.exp(s - s.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
    return s

ex1_w = softmax_rows(np.array([2.0, 1.0, 0.1]))
print("weights:", ex1_w.round(3))
print("sum:", round(float(ex1_w.sum()), 3))
```

**Expected output**

```text
weights: [0.659 0.242 0.099]
sum: 1.0
```

## Exercise 2: Scaled scores

Two tokens have the query and key matrices given in the file, with d equal to 4. Compute the scores, Q times K transposed divided by the square root of 4. Print the scores, then their row softmax rounded to 2 places.

**Starter code**

```python
ex2_Q = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 2.0]])
ex2_K = np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 0.0, 2.0, 0.0]])
# TODO: ex2_scores = ex2_Q @ ex2_K.T / np.sqrt(4)
# print(ex2_scores)
# print(softmax_rows(ex2_scores).round(2))
```

**Expected output**

```text
[[1. 2.]
 [2. 0.]]
[[0.27 0.73]
 [0.88 0.12]]
```

## Exercise 3: An attention function

Write an attention function that takes Q, K and V and returns the weights and the output. Use the three tokens one zero, zero one and one one as Q, K and V at once. Print the weights, their row sums and the output, all rounded.

**Starter code**

```python
def attention(Q, K, V):
    # TODO: w = softmax_rows(Q @ K.T / np.sqrt(Q.shape[1])); return w, w @ V
    return None, None

ex3_X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
ex3_w, ex3_out = attention(ex3_X, ex3_X, ex3_X)
# TODO: print the weights (round 2), the row sums (round 3) and the output (round 2)
```

**Expected output**

```text
weights:
[[0.4  0.2  0.4 ]
 [0.2  0.4  0.4 ]
 [0.25 0.25 0.5 ]]
row sums: [1. 1. 1.]
output:
[[0.8  0.6 ]
 [0.6  0.8 ]
 [0.75 0.75]]
```

---

## Solutions

### Exercise 1: Softmax a row

```python
def softmax_rows(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

ex1_w = softmax_rows(np.array([2.0, 1.0, 0.1]))
print("weights:", ex1_w.round(3))
print("sum:", round(float(ex1_w.sum()), 3))
```

### Exercise 2: Scaled scores

```python
ex2_Q = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 2.0]])
ex2_K = np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 0.0, 2.0, 0.0]])
ex2_scores = ex2_Q @ ex2_K.T / np.sqrt(4)
print(ex2_scores)
print(softmax_rows(ex2_scores).round(2))
```

### Exercise 3: An attention function

```python
def attention(Q, K, V):
    w = softmax_rows(Q @ K.T / np.sqrt(Q.shape[1]))
    return w, w @ V

ex3_X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
ex3_w, ex3_out = attention(ex3_X, ex3_X, ex3_X)
print("weights:")
print(ex3_w.round(2))
print("row sums:", ex3_w.sum(1).round(3))
print("output:")
print(ex3_out.round(2))
```
