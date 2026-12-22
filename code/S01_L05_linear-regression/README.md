# Lab for Lecture 5: Linear regression

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L05_linear-regression_lab_starter.py` (fill in the TODOs) and `S01_L05_linear-regression_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
```

## Exercise 1: Find a perfect line

The points 1, 2, 3 and 4 have y values 5, 8, 11 and 14, which follow y equals 3 times x plus 2 exactly. Fit a LinearRegression and print the slope and intercept rounded to 2 places.

**Starter code**

```python
ex1_x = np.array([[1], [2], [3], [4]])   # 2-D: 4 rows, 1 feature
ex1_y = np.array([5, 8, 11, 14])
# TODO: fit ex1_model = LinearRegression().fit(...)
# print("slope:", round(float(ex1_model.coef_[0]), 2),
#       "intercept:", round(float(ex1_model.intercept_), 2))
```

**Expected output**

```text
slope: 3.0 intercept: 2.0
```

## Exercise 2: Predict a test score

Students who studied 1 to 5 hours scored 52, 57, 61, 68 and 72. Fit a line, print the slope and intercept rounded to 2 places, then predict the score for 6 hours.

**Starter code**

```python
ex2_hours = np.array([[1], [2], [3], [4], [5]])
ex2_score = np.array([52, 57, 61, 68, 72])
# TODO: fit ex2_model on hours and scores
# TODO: print the slope and intercept rounded to 2 places
# TODO: print the prediction for 6 hours, rounded to 1 place
```

**Expected output**

```text
slope: 5.1 intercept: 46.7
6 hours -> [77.3]
```

## Exercise 3: Least squares by hand

For the data in exercise 2, compute the least squares slope yourself: the sum of x deviation times y deviation, divided by the sum of x deviation squared. Then the intercept is mean y minus slope times mean x.

**Starter code**

```python
ex3_x = ex2_hours[:, 0]
ex3_y = ex2_score
# TODO: ex3_dx = ex3_x - ex3_x.mean(); ex3_dy = ex3_y - ex3_y.mean()
# TODO: ex3_slope = sum(dx * dy) / sum(dx ** 2)
# TODO: ex3_intercept = mean(y) - ex3_slope * mean(x)
# print("by hand:", round(float(ex3_slope), 2), round(float(ex3_intercept), 2))
```

**Expected output**

```text
by hand: 5.1 46.7
matches sklearn: True
```

---

## Solutions

### Exercise 1: Find a perfect line

```python
ex1_x = np.array([[1], [2], [3], [4]])   # 2-D: 4 rows, 1 feature
ex1_y = np.array([5, 8, 11, 14])
ex1_model = LinearRegression().fit(ex1_x, ex1_y)
print("slope:", round(float(ex1_model.coef_[0]), 2),
      "intercept:", round(float(ex1_model.intercept_), 2))
```

### Exercise 2: Predict a test score

```python
ex2_hours = np.array([[1], [2], [3], [4], [5]])
ex2_score = np.array([52, 57, 61, 68, 72])
ex2_model = LinearRegression().fit(ex2_hours, ex2_score)
print("slope:", round(float(ex2_model.coef_[0]), 2),
      "intercept:", round(float(ex2_model.intercept_), 2))
print("6 hours ->", ex2_model.predict([[6]]).round(1))
```

### Exercise 3: Least squares by hand

```python
ex3_x = ex2_hours[:, 0]
ex3_y = ex2_score
ex3_dx = ex3_x - ex3_x.mean()
ex3_dy = ex3_y - ex3_y.mean()
ex3_slope = np.sum(ex3_dx * ex3_dy) / np.sum(ex3_dx ** 2)
ex3_intercept = ex3_y.mean() - ex3_slope * ex3_x.mean()
print("by hand:", round(float(ex3_slope), 2), round(float(ex3_intercept), 2))
print("matches sklearn:", bool(np.isclose(ex3_slope, ex2_model.coef_[0])))
```
