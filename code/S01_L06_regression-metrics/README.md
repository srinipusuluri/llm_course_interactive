# Lab for Lecture 6: Regression metrics

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L06_regression-metrics_lab_starter.py` (fill in the TODOs) and `S01_L06_regression-metrics_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
```

## Exercise 1: MAE by hand

The real values are 10, 12, 15 and 20, and the predictions are 11, 12, 13 and 24. Compute the MAE yourself with np.abs and np.mean, then print it next to scikit-learn's answer.

**Starter code**

```python
ex1_true = np.array([10.0, 12.0, 15.0, 20.0])
ex1_pred = np.array([11.0, 12.0, 13.0, 24.0])
# TODO: ex1_mae = mean of the absolute errors
# print("MAE by hand:", float(ex1_mae))
# print("MAE sklearn:", float(mean_absolute_error(ex1_true, ex1_pred)))
```

**Expected output**

```text
MAE by hand: 1.75
MAE sklearn: 1.75
```

## Exercise 2: RMSE by hand

Using the same values, compute the RMSE yourself: square the errors, take the mean, then the square root. Print it rounded to 3 places, then print whether it's bigger than the MAE.

**Starter code**

```python
# TODO: ex2_rmse = square root of the mean of the squared errors
ex2_rmse = 0.0
# print("RMSE:", round(float(ex2_rmse), 3))
# print("RMSE > MAE:", bool(ex2_rmse > ex1_mae))
```

**Expected output**

```text
RMSE: 2.291
RMSE > MAE: True
```

## Exercise 3: R squared by hand

Compute R squared yourself as 1 minus the sum of squared errors over the total sum of squares around the mean. Then score a lazy model that always predicts the mean, using r2_score.

**Starter code**

```python
# TODO: ex3_ss_res = sum of (true - pred) squared
# TODO: ex3_ss_tot = sum of (true - mean of true) squared
# TODO: print 1 - ex3_ss_res / ex3_ss_tot, rounded to 3 places
ex3_lazy = np.full(4, ex1_true.mean())   # always guess the mean
# print("lazy R2:", float(r2_score(ex1_true, ex3_lazy)))
```

**Expected output**

```text
R2 by hand: 0.63
R2 sklearn: 0.63
lazy R2: 0.0
```

---

## Solutions

### Exercise 1: MAE by hand

```python
ex1_true = np.array([10.0, 12.0, 15.0, 20.0])
ex1_pred = np.array([11.0, 12.0, 13.0, 24.0])
ex1_mae = np.mean(np.abs(ex1_true - ex1_pred))
print("MAE by hand:", float(ex1_mae))
print("MAE sklearn:", float(mean_absolute_error(ex1_true, ex1_pred)))
```

### Exercise 2: RMSE by hand

```python
ex2_rmse = np.sqrt(np.mean((ex1_true - ex1_pred) ** 2))
print("RMSE:", round(float(ex2_rmse), 3))
print("RMSE > MAE:", bool(ex2_rmse > ex1_mae))
```

### Exercise 3: R squared by hand

```python
ex3_ss_res = np.sum((ex1_true - ex1_pred) ** 2)
ex3_ss_tot = np.sum((ex1_true - ex1_true.mean()) ** 2)
print("R2 by hand:", round(float(1 - ex3_ss_res / ex3_ss_tot), 3))
print("R2 sklearn:", round(float(r2_score(ex1_true, ex1_pred)), 3))
ex3_lazy = np.full(4, ex1_true.mean())   # always guess the mean
print("lazy R2:", float(r2_score(ex1_true, ex3_lazy)))
```
