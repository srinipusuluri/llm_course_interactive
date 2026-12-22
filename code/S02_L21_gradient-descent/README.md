# Lab for Lecture 21: Gradient descent

Section 2: Deep Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S02_L21_gradient-descent_lab_starter.py` (fill in the TODOs) and `S02_L21_gradient-descent_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

## Exercise 1: One step by hand

The loss is w minus 5, squared, so the gradient is 2 times w minus 5. Start at w of 1 with a learning rate of 0.25. Compute the gradient, take one update step, and print both.

**Starter code**

```python
ex1_w = 1.0
ex1_lr = 0.25
# TODO: ex1_grad = 2 * (ex1_w - 5)
# TODO: update ex1_w with the gradient-descent rule
# print("gradient:", ex1_grad)
# print("new w:", ex1_w)
```

**Expected output**

```text
gradient: -8.0
new w: 3.0
```

## Exercise 2: Walk down to -2

Now the loss is w plus 2, squared, with gradient 2 times w plus 2. Start at w of 4, use a learning rate of 0.1 and take 30 steps in a loop. Print w rounded to 4 places.

**Starter code**

```python
ex2_w = 4.0
for ex2_step in range(30):
    # TODO: ex2_w = ex2_w - 0.1 * (2 * (ex2_w + 2))
    pass
print("w after 30 steps:", round(ex2_w, 4))
```

**Expected output**

```text
w after 30 steps: -1.9926
```

## Exercise 3: Compare learning rates

Write descend, taking a learning rate, that runs 20 steps on the lesson's loss, w minus 3 squared, from w of 0 and returns w. Print w and the loss for learning rates 0.01, 0.1 and 1.1.

**Starter code**

```python
def descend(lr, steps=20, w=0.0):
    # TODO: repeat steps times: w = w - lr * 2 * (w - 3)
    return w

for ex3_lr in (0.01, 0.1, 1.1):
    ex3_w = descend(ex3_lr)
    # print(f"lr={ex3_lr}: w={ex3_w:.3f}  loss={(ex3_w - 3) ** 2:.3f}")
```

**Expected output**

```text
lr=0.01: w=0.997  loss=4.011
lr=0.1: w=2.965  loss=0.001
lr=1.1: w=-112.013  loss=13227.944
```

---

## Solutions

### Exercise 1: One step by hand

```python
ex1_w = 1.0
ex1_lr = 0.25
ex1_grad = 2 * (ex1_w - 5)
ex1_w = ex1_w - ex1_lr * ex1_grad
print("gradient:", ex1_grad)
print("new w:", ex1_w)
```

### Exercise 2: Walk down to -2

```python
ex2_w = 4.0
for ex2_step in range(30):
    ex2_w = ex2_w - 0.1 * (2 * (ex2_w + 2))
print("w after 30 steps:", round(ex2_w, 4))
```

### Exercise 3: Compare learning rates

```python
def descend(lr, steps=20, w=0.0):
    for _ in range(steps):
        w = w - lr * 2 * (w - 3)
    return w

for ex3_lr in (0.01, 0.1, 1.1):
    ex3_w = descend(ex3_lr)
    print(f"lr={ex3_lr}: w={ex3_w:.3f}  loss={(ex3_w - 3) ** 2:.3f}")
```
