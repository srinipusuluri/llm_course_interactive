# Lab for Lecture 43: Quantization

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L43_quantization_lab_starter.py` (fill in the TODOs) and `S03_L43_quantization_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: How much memory?

Write a function memory_gb that takes a number of parameters and bytes per parameter and returns gigabytes. For a 13 billion parameter model, print the memory at fp32, fp16, int8 and int4, which use 4, 2, 1 and 0.5 bytes.

**Starter code**

```python
def memory_gb(params, bytes_per_param):
    # TODO: return params * bytes_per_param / 1e9
    return 0.0

for ex1_name, ex1_b in (("fp32", 4), ("fp16", 2), ("int8", 1), ("int4", 0.5)):
    # TODO: print(ex1_name, "->", memory_gb(13e9, ex1_b), "GB")
    pass
```

**Expected output**

```text
fp32 -> 52.0 GB
fp16 -> 26.0 GB
int8 -> 13.0 GB
int4 -> 6.5 GB
```

## Exercise 2: Quantize four weights

Quantize the weights 0.31, minus 0.84, 0.05 and 0.62 to int8: scale is the largest absolute weight over 127, then round. Print the int8 values, the dequantized weights rounded to 3 places, and the largest error.

**Starter code**

```python
ex2_w = np.array([0.31, -0.84, 0.05, 0.62], dtype=np.float32)
# TODO: ex2_scale = np.abs(ex2_w).max() / 127
# TODO: ex2_q = np.round(ex2_w / ex2_scale).astype(np.int8)
# TODO: ex2_hat = ex2_q.astype(np.float32) * ex2_scale
# TODO: print the int8 values, ex2_hat.round(3) and the max abs error (4 places)
```

**Expected output**

```text
int8: [  47 -127    8   94]
back: [ 0.311 -0.84   0.053  0.622]
max error: 0.0029
```

## Exercise 3: 8 bits versus 4 bits

Write a function quantize that takes weights and a number of levels, quantizes and dequantizes them in one go. For 2000 random weights, compare the mean absolute error with 127 levels for 8 bits and 7 levels for 4 bits.

**Starter code**

```python
def quantize(w, levels):
    # TODO: scale = np.abs(w).max() / levels
    # TODO: return np.round(w / scale) * scale
    return w

ex3_w = np.random.default_rng(42).normal(size=2000).astype(np.float32)
for ex3_bits, ex3_levels in ((8, 127), (4, 7)):
    ex3_err = float(np.abs(ex3_w - quantize(ex3_w, ex3_levels)).mean())
    print(ex3_bits, "bits -> mean abs error", round(ex3_err, 4))
```

**Expected output**

```text
8 bits -> mean abs error 0.0074
4 bits -> mean abs error 0.1318
```

---

## Solutions

### Exercise 1: How much memory?

```python
def memory_gb(params, bytes_per_param):
    return params * bytes_per_param / 1e9

for ex1_name, ex1_b in (("fp32", 4), ("fp16", 2), ("int8", 1), ("int4", 0.5)):
    print(ex1_name, "->", memory_gb(13e9, ex1_b), "GB")
```

### Exercise 2: Quantize four weights

```python
ex2_w = np.array([0.31, -0.84, 0.05, 0.62], dtype=np.float32)
ex2_scale = np.abs(ex2_w).max() / 127
ex2_q = np.round(ex2_w / ex2_scale).astype(np.int8)
ex2_hat = ex2_q.astype(np.float32) * ex2_scale
print("int8:", ex2_q)
print("back:", ex2_hat.round(3))
print("max error:", round(float(np.abs(ex2_w - ex2_hat).max()), 4))
```

### Exercise 3: 8 bits versus 4 bits

```python
def quantize(w, levels):
    scale = np.abs(w).max() / levels
    return np.round(w / scale) * scale

ex3_w = np.random.default_rng(42).normal(size=2000).astype(np.float32)
for ex3_bits, ex3_levels in ((8, 127), (4, 7)):
    ex3_err = float(np.abs(ex3_w - quantize(ex3_w, ex3_levels)).mean())
    print(ex3_bits, "bits -> mean abs error", round(ex3_err, 4))
```
