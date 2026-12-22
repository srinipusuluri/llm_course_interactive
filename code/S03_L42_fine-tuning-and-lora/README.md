# Lab for Lecture 42: Fine-tuning & LoRA

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L42_fine-tuning-and-lora_lab_starter.py` (fill in the TODOs) and `S03_L42_fine-tuning-and-lora_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Count the parameters

Write a function lora_counts that takes the output size, input size and rank, and returns the full count and the LoRA count. For a 768 by 768 layer with rank 8, print both counts and the fraction as a percent.

**Starter code**

```python
def lora_counts(d_out, d_in, r):
    # TODO: full = d_out * d_in;  lora = r * d_in + d_out * r
    return 0, 0

ex1_full, ex1_lora = lora_counts(768, 768, 8)
print("full:", ex1_full)
print("LoRA:", ex1_lora)
# TODO: print(f"fraction: {ex1_lora / ex1_full:.2%}")
```

**Expected output**

```text
full: 589824
LoRA: 12288
fraction: 2.08%
```

## Exercise 2: Try different ranks

A big model has 4096 by 4096 layers. Using lora_counts, loop over the ranks 4, 8 and 64, and print each rank with its LoRA parameter count and the fraction trained as a percent.

**Starter code**

```python
for ex2_r in (4, 8, 64):
    # TODO: ex2_full, ex2_lora = lora_counts(4096, 4096, ex2_r)
    # TODO: print("rank", ex2_r, "->", ex2_lora, f"({ex2_lora / ex2_full:.2%})")
    pass
```

**Expected output**

```text
rank 4 -> 32768 (0.20%)
rank 8 -> 65536 (0.39%)
rank 64 -> 524288 (3.12%)
```

## Exercise 3: Low rank, for real

Make a 6 by 6 W, a 2 by 6 A and a zero 6 by 2 B. Check the output for an input of all ones is unchanged. Then give B random values, as if trained, and print the rank of W and of B times A, and whether the output changed.

**Starter code**

```python
ex3_rng = np.random.default_rng(1)
ex3_W = ex3_rng.normal(size=(6, 6))
ex3_A = ex3_rng.normal(size=(2, 6)) * 0.01
ex3_B = np.zeros((6, 2))
ex3_x = np.ones(6)
# TODO: print("same output at start:", np.allclose(ex3_W @ ex3_x, (ex3_W + ex3_B @ ex3_A) @ ex3_x))
ex3_B = ex3_rng.normal(size=(6, 2))   # pretend training changed B
# TODO: ex3_delta = ex3_B @ ex3_A
# TODO: print the ranks with np.linalg.matrix_rank, then whether the output changed
```

**Expected output**

```text
same output at start: True
rank of W: 6
rank of B @ A: 2
output changed: True
```

---

## Solutions

### Exercise 1: Count the parameters

```python
def lora_counts(d_out, d_in, r):
    full = d_out * d_in
    lora = r * d_in + d_out * r
    return full, lora

ex1_full, ex1_lora = lora_counts(768, 768, 8)
print("full:", ex1_full)
print("LoRA:", ex1_lora)
print(f"fraction: {ex1_lora / ex1_full:.2%}")
```

### Exercise 2: Try different ranks

```python
for ex2_r in (4, 8, 64):
    ex2_full, ex2_lora = lora_counts(4096, 4096, ex2_r)
    print("rank", ex2_r, "->", ex2_lora, f"({ex2_lora / ex2_full:.2%})")
```

### Exercise 3: Low rank, for real

```python
ex3_rng = np.random.default_rng(1)
ex3_W = ex3_rng.normal(size=(6, 6))
ex3_A = ex3_rng.normal(size=(2, 6)) * 0.01
ex3_B = np.zeros((6, 2))
ex3_x = np.ones(6)
print("same output at start:", np.allclose(ex3_W @ ex3_x, (ex3_W + ex3_B @ ex3_A) @ ex3_x))
ex3_B = ex3_rng.normal(size=(6, 2))   # pretend training changed B
ex3_delta = ex3_B @ ex3_A
print("rank of W:", int(np.linalg.matrix_rank(ex3_W)))
print("rank of B @ A:", int(np.linalg.matrix_rank(ex3_delta)))
print("output changed:", not np.allclose(ex3_W @ ex3_x, (ex3_W + ex3_delta) @ ex3_x))
```
