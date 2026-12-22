# Lab for Lecture 36: The transformer block

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L36_the-transformer-block_lab_starter.py` (fill in the TODOs) and `S03_L36_the-transformer-block_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Layer norm by hand

Write a layernorm function: subtract the mean of the last axis, divide by the standard deviation plus a tiny ten to the minus five. Apply it to 1, 2, 3 and 4, then print the result, its mean and its standard deviation to 3 places.

**Starter code**

```python
def layernorm(x):
    # TODO: return (x - mean) / (std + 1e-5), using axis -1 with keepdims=True
    return x

ex1_x = np.array([1.0, 2.0, 3.0, 4.0])
ex1_y = layernorm(ex1_x)
print("normalized:", ex1_y.round(3))
print("mean:", round(float(ex1_y.mean()), 3), "std:", round(float(ex1_y.std()), 3))
```

**Expected output**

```text
normalized: [-1.342 -0.447  0.447  1.342]
mean: 0.0 std: 1.0
```

## Exercise 2: GELU versus ReLU

Apply ReLU and the lesson's GELU formula to the inputs minus 2, minus 1, 0, 1 and 2. Print both, with GELU rounded to 3 places. Look at how GELU lets small negative values through.

**Starter code**

```python
# TODO: gelu = lambda x: 0.5 * x * (1 + np.tanh(0.79788 * (x + 0.044715 * x**3)))
gelu = lambda x: x
ex2_z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
# print("relu:", np.maximum(0, ex2_z))
# print("gelu:", gelu(ex2_z).round(3))
```

**Expected output**

```text
relu: [0. 0. 0. 1. 2.]
gelu: [-0.045 -0.159  0.     0.841  1.955]
```

## Exercise 3: A residual FFN layer

Write ffn_block, which returns x plus gelu of layernorm of x times W1, all times W2. Run it on 3 tokens of 4 numbers and print the shapes and row 0 before and after. Then show that with W2 all zeros, the output equals the input.

**Starter code**

```python
ex3_rng = np.random.default_rng(0)
ex3_W1 = ex3_rng.normal(size=(4, 16)) * 0.3
ex3_W2 = ex3_rng.normal(size=(16, 4)) * 0.3
def ffn_block(x, W1, W2):
    # TODO: return x + gelu(layernorm(x) @ W1) @ W2
    return x

ex3_x = ex3_rng.normal(size=(3, 4))
ex3_y = ffn_block(ex3_x, ex3_W1, ex3_W2)
# TODO: print the shapes, then row 0 of ex3_x and of ex3_y rounded to 2 places
# TODO: run ffn_block with np.zeros((16, 4)) as W2 and check it equals ex3_x
```

**Expected output**

```text
shape in: (3, 4) shape out: (3, 4)
row 0 before: [-0.57 -1.03 -1.04  0.27]
row 0 after:  [-0.21 -1.36 -0.6   0.08]
with W2 = 0, output equals input: True
```

---

## Solutions

### Exercise 1: Layer norm by hand

```python
def layernorm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)

ex1_x = np.array([1.0, 2.0, 3.0, 4.0])
ex1_y = layernorm(ex1_x)
print("normalized:", ex1_y.round(3))
print("mean:", round(float(ex1_y.mean()), 3), "std:", round(float(ex1_y.std()), 3))
```

### Exercise 2: GELU versus ReLU

```python
gelu = lambda x: 0.5 * x * (1 + np.tanh(0.79788 * (x + 0.044715 * x**3)))
ex2_z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("relu:", np.maximum(0, ex2_z))
print("gelu:", gelu(ex2_z).round(3))
```

### Exercise 3: A residual FFN layer

```python
ex3_rng = np.random.default_rng(0)
ex3_W1 = ex3_rng.normal(size=(4, 16)) * 0.3
ex3_W2 = ex3_rng.normal(size=(16, 4)) * 0.3
def ffn_block(x, W1, W2):
    return x + gelu(layernorm(x) @ W1) @ W2

ex3_x = ex3_rng.normal(size=(3, 4))
ex3_y = ffn_block(ex3_x, ex3_W1, ex3_W2)
print("shape in:", ex3_x.shape, "shape out:", ex3_y.shape)
print("row 0 before:", ex3_x[0].round(2))
print("row 0 after: ", ex3_y[0].round(2))
ex3_same = ffn_block(ex3_x, ex3_W1, np.zeros((16, 4)))
print("with W2 = 0, output equals input:", bool(np.allclose(ex3_x, ex3_same)))
```
