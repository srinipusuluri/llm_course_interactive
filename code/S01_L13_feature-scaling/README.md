# Lab for Lecture 13: Feature scaling

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L13_feature-scaling_lab_starter.py` (fill in the TODOs) and `S01_L13_feature-scaling_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
```

## Exercise 1: Standardize by hand

Take the values 10, 20, 30 and 40. Print their mean and standard deviation, then standardize them yourself: subtract the mean, divide by the standard deviation, and print the result rounded to 3 places.

**Starter code**

```python
ex1_x = np.array([10.0, 20.0, 30.0, 40.0])
# TODO: print("mean:", float(ex1_x.mean()), "std:", round(float(ex1_x.std()), 3))
# TODO: ex1_z = (ex1_x - mean) / std
# print("scaled:", ex1_z.round(3))
```

**Expected output**

```text
mean: 25.0 std: 11.18
scaled: [-1.342 -0.447  0.447  1.342]
```

## Exercise 2: Height and salary

Four people with height in centimeters and yearly salary. Fit a StandardScaler, print the learned means rounded to 1 place and standard deviations rounded to 1 place, then the scaled table rounded to 2 places.

**Starter code**

```python
ex2_X = np.array([[150, 50000], [160, 60000], [170, 55000], [180, 75000]], dtype=float)
# TODO: ex2_scaler = StandardScaler().fit(ex2_X)
# print("means:", ex2_scaler.mean_.round(1))
# print("stds :", ex2_scaler.scale_.round(1))
# print(ex2_scaler.transform(ex2_X).round(2))
```

**Expected output**

```text
means: [  165. 60000.]
stds : [  11.2 9354.1]
[[-1.34 -1.07]
 [-0.45  0.  ]
 [ 0.45 -0.53]
 [ 1.34  1.6 ]]
```

## Exercise 3: Fit on train only

Fit a scaler on the training values 1 to 5 only. Print the training mean and standard deviation, then transform the test values 3 and 7 with that same scaler and print them rounded to 3 places.

**Starter code**

```python
ex3_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
ex3_test = np.array([[3.0], [7.0]])
# TODO: fit ex3_scaler on ex3_train only
# print("train mean:", float(ex3_scaler.mean_[0]), "train std:", round(float(ex3_scaler.scale_[0]), 3))
# print("test scaled:", ex3_scaler.transform(ex3_test).ravel().round(3))
```

**Expected output**

```text
train mean: 3.0 train std: 1.414
test scaled: [0.    2.828]
```

---

## Solutions

### Exercise 1: Standardize by hand

```python
ex1_x = np.array([10.0, 20.0, 30.0, 40.0])
print("mean:", float(ex1_x.mean()), "std:", round(float(ex1_x.std()), 3))
ex1_z = (ex1_x - ex1_x.mean()) / ex1_x.std()
print("scaled:", ex1_z.round(3))
```

### Exercise 2: Height and salary

```python
ex2_X = np.array([[150, 50000], [160, 60000], [170, 55000], [180, 75000]], dtype=float)
ex2_scaler = StandardScaler().fit(ex2_X)
print("means:", ex2_scaler.mean_.round(1))
print("stds :", ex2_scaler.scale_.round(1))
print(ex2_scaler.transform(ex2_X).round(2))
```

### Exercise 3: Fit on train only

```python
ex3_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
ex3_test = np.array([[3.0], [7.0]])
ex3_scaler = StandardScaler().fit(ex3_train)
print("train mean:", float(ex3_scaler.mean_[0]), "train std:", round(float(ex3_scaler.scale_[0]), 3))
print("test scaled:", ex3_scaler.transform(ex3_test).ravel().round(3))
```
