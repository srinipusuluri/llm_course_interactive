# Lab for Lecture 2: What Is Machine Learning?

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L02_what-is-machine-learning_lab_starter.py` (fill in the TODOs) and `S01_L02_what-is-machine-learning_lab_solution.py` (check your work).

These labs use NumPy. Install it once with `pip install numpy`, then run a file with `python <file>.py` (or `python3` on macOS/Linux), in VS Code with ▶ Run, or paste it into a Google Colab cell (Colab already has NumPy).

## Exercise 1: Learn a new rule

These examples follow a hidden rule. Use np.polyfit to learn w and b, then predict y for x = 8.

**Starter code**

```python
import numpy as np
x = np.array([0, 1, 2, 3, 4, 5])
y = np.array([-2, 1, 4, 7, 10, 13])
```

**Expected output**

```text
learned w=3.00, b=-2.00
prediction for x=8: 22.0
```

## Exercise 2: Celsius to Fahrenheit

Learn the conversion from five temperature pairs, then predict 25 °C and 100 °C.

**Starter code**

```python
import numpy as np
celsius    = np.array([0, 10, 20, 30, 40])
fahrenheit = np.array([32, 50, 68, 86, 104])
```

**Expected output**

```text
learned rule: F = 1.80 * C + 32.00
25 C -> 77.0 F
100 C -> 212.0 F
```

## Exercise 3: Real data is noisy

Fit hours studied against test scores, predict the score for 8 hours, then print the mean absolute error on the training data.

**Starter code**

```python
import numpy as np
hours  = np.array([1, 2, 3, 4, 5, 6])
scores = np.array([52, 55, 61, 64, 70, 73])
```

**Expected output**

```text
learned w=4.37, b=47.20
predicted score for 8 hours: 82.2
mean absolute error: 0.69
```

---

## Solutions

### Exercise 1: Learn a new rule

```python
import numpy as np
x = np.array([0, 1, 2, 3, 4, 5])
y = np.array([-2, 1, 4, 7, 10, 13])
w, b = np.polyfit(x, y, 1)              # training
print(f"learned w={w:.2f}, b={b:.2f}")
print("prediction for x=8:", round(w * 8 + b, 2))
```

### Exercise 2: Celsius to Fahrenheit

```python
import numpy as np
celsius    = np.array([0, 10, 20, 30, 40])
fahrenheit = np.array([32, 50, 68, 86, 104])
w, b = np.polyfit(celsius, fahrenheit, 1)
print(f"learned rule: F = {w:.2f} * C + {b:.2f}")
for c in [25, 100]:
    print(f"{c} C -> {round(w * c + b, 1)} F")
```

### Exercise 3: Real data is noisy

```python
import numpy as np
hours  = np.array([1, 2, 3, 4, 5, 6])
scores = np.array([52, 55, 61, 64, 70, 73])
w, b = np.polyfit(hours, scores, 1)
print(f"learned w={w:.2f}, b={b:.2f}")
print("predicted score for 8 hours:", round(w * 8 + b, 1))
predictions = w * hours + b                    # the model's guesses
mae = np.mean(np.abs(scores - predictions))   # average size of a mistake
print("mean absolute error:", round(mae, 2))
```
