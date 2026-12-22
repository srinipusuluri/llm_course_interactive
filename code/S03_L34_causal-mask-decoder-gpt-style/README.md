# Lab for Lecture 34: Causal mask (decoder / GPT-style)

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L34_causal-mask-decoder-gpt-style_lab_starter.py` (fill in the TODOs) and `S03_L34_causal-mask-decoder-gpt-style_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Build the mask

Build the causal mask for 3 tokens with np.triu and k equal to 1, as booleans. Print it as zeros and ones, then print how many positions it hides.

**Starter code**

```python
# TODO: ex1_mask = np.triu(np.ones((3, 3)), k=1).astype(bool)
# print(ex1_mask.astype(int))
# print("hidden positions:", int(ex1_mask.sum()))
```

**Expected output**

```text
[[0 1 1]
 [0 0 1]
 [0 0 0]]
hidden positions: 3
```

## Exercise 2: Masked softmax

Write causal_softmax for a table of scores: copy the scores, set the future positions to minus infinity, then do a row softmax. Apply it to a 4 by 4 table of zeros and print the weights rounded to 2 places.

**Starter code**

```python
def causal_softmax(scores):
    n = scores.shape[0]
    s = scores.copy()
    # TODO: set the upper triangle (k=1) of s to -np.inf
    # TODO: softmax each row of s and return it
    return s

# print(causal_softmax(np.zeros((4, 4))).round(2))
```

**Expected output**

```text
[[1.   0.   0.   0.  ]
 [0.5  0.5  0.   0.  ]
 [0.33 0.33 0.33 0.  ]
 [0.25 0.25 0.25 0.25]]
```

## Exercise 3: No peeking

Compute causal attention outputs for 4 tokens. Then change the value vector of the last token to 100 and recompute. Print whether the outputs of tokens 0 to 2 changed, and whether token 3 changed.

**Starter code**

```python
ex3_rng = np.random.default_rng(7)
ex3_Q = ex3_rng.normal(size=(4, 3)); ex3_K = ex3_rng.normal(size=(4, 3))
ex3_V = ex3_rng.normal(size=(4, 3))
ex3_w = causal_softmax(ex3_Q @ ex3_K.T / np.sqrt(3))
# TODO: ex3_out1 = ex3_w @ ex3_V
# TODO: ex3_V2 = a copy of ex3_V with row 3 set to 100.0; ex3_out2 = ex3_w @ ex3_V2
# TODO: print whether rows 0-2 of out1 and out2 are allclose, and whether row 3 is
```

**Expected output**

```text
tokens 0-2 unchanged: True
token 3 unchanged: False
```

---

## Solutions

### Exercise 1: Build the mask

```python
ex1_mask = np.triu(np.ones((3, 3)), k=1).astype(bool)
print(ex1_mask.astype(int))
print("hidden positions:", int(ex1_mask.sum()))
```

### Exercise 2: Masked softmax

```python
def causal_softmax(scores):
    n = scores.shape[0]
    s = scores.copy()
    s[np.triu(np.ones((n, n)), k=1).astype(bool)] = -np.inf
    w = np.exp(s - s.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)

print(causal_softmax(np.zeros((4, 4))).round(2))
```

### Exercise 3: No peeking

```python
ex3_rng = np.random.default_rng(7)
ex3_Q = ex3_rng.normal(size=(4, 3)); ex3_K = ex3_rng.normal(size=(4, 3))
ex3_V = ex3_rng.normal(size=(4, 3))
ex3_w = causal_softmax(ex3_Q @ ex3_K.T / np.sqrt(3))
ex3_out1 = ex3_w @ ex3_V
ex3_V2 = ex3_V.copy(); ex3_V2[3] = 100.0
ex3_out2 = ex3_w @ ex3_V2
print("tokens 0-2 unchanged:", bool(np.allclose(ex3_out1[:3], ex3_out2[:3])))
print("token 3 unchanged:", bool(np.allclose(ex3_out1[3], ex3_out2[3])))
```
