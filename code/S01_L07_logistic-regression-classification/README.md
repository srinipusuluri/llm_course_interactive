# Lab for Lecture 7: Logistic regression (classification)

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L07_logistic-regression-classification_lab_starter.py` (fill in the TODOs) and `S01_L07_logistic-regression-classification_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
```

## Exercise 1: Pass or fail

Eight students studied 1 to 8 hours, and only those with 5 or more hours passed. Fit a LogisticRegression on this data and predict the class for students who studied 2 hours and 7 hours.

**Starter code**

```python
ex1_hours = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
ex1_passed = np.array([0, 0, 0, 0, 1, 1, 1, 1])
# TODO: ex1_clf = LogisticRegression().fit(...)
# print("predictions:", ex1_clf.predict([[2], [7]]).tolist())
```

**Expected output**

```text
predictions: [0, 1]
```

## Exercise 2: Probabilities and 0.5

With the model from exercise 1, print predict_proba for 3 hours and 5.5 hours, rounded to 3 places. Then apply the 0.5 threshold to the pass column yourself and check it matches predict.

**Starter code**

```python
ex2_new = np.array([[3.0], [5.5]])
# TODO: ex2_proba = ex1_clf.predict_proba(ex2_new); print it rounded to 3 places
# TODO: ex2_mine = 1 where the pass column (index 1) is at least 0.5, else 0
# print("by threshold:", ex2_mine.tolist())
# print("predict     :", ex1_clf.predict(ex2_new).tolist())
```

**Expected output**

```text
proba: [[0.853, 0.147], [0.237, 0.763]]
by threshold: [0, 1]
predict     : [0, 1]
```

## Exercise 3: A scaled pipeline

Features are hours studied and minutes on the phone, on very different scales. Split with a test size of 0.25, random state 0 and stratify, fit a scaler plus logistic regression pipeline, and print test accuracy and pass chances.

**Starter code**

```python
ex3_X = np.array([[1, 240], [2, 200], [2, 260], [3, 150], [3, 220], [4, 180],
                  [5, 90], [5, 160], [6, 60], [7, 120], [8, 30], [9, 45]])
ex3_y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
# TODO: split into ex3_Xtr, ex3_Xte, ex3_ytr, ex3_yte
# TODO: ex3_clf = make_pipeline(StandardScaler(), LogisticRegression())
# TODO: fit, print the test accuracy rounded to 3 places
# TODO: print the pass chance for [[6, 100], [2, 240]] rounded to 3 places
```

**Expected output**

```text
test accuracy: 1.0
pass chance: [0.848, 0.111]
```

---

## Solutions

### Exercise 1: Pass or fail

```python
ex1_hours = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
ex1_passed = np.array([0, 0, 0, 0, 1, 1, 1, 1])
ex1_clf = LogisticRegression().fit(ex1_hours, ex1_passed)
print("predictions:", ex1_clf.predict([[2], [7]]).tolist())
```

### Exercise 2: Probabilities and 0.5

```python
ex2_new = np.array([[3.0], [5.5]])
ex2_proba = ex1_clf.predict_proba(ex2_new)
print("proba:", ex2_proba.round(3).tolist())
ex2_mine = (ex2_proba[:, 1] >= 0.5).astype(int)
print("by threshold:", ex2_mine.tolist())
print("predict     :", ex1_clf.predict(ex2_new).tolist())
```

### Exercise 3: A scaled pipeline

```python
ex3_X = np.array([[1, 240], [2, 200], [2, 260], [3, 150], [3, 220], [4, 180],
                  [5, 90], [5, 160], [6, 60], [7, 120], [8, 30], [9, 45]])
ex3_y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
ex3_Xtr, ex3_Xte, ex3_ytr, ex3_yte = train_test_split(
    ex3_X, ex3_y, test_size=0.25, random_state=0, stratify=ex3_y)
ex3_clf = make_pipeline(StandardScaler(), LogisticRegression())
ex3_clf.fit(ex3_Xtr, ex3_ytr)
print("test accuracy:", round(float(ex3_clf.score(ex3_Xte, ex3_yte)), 3))
ex3_p = ex3_clf.predict_proba([[6, 100], [2, 240]])[:, 1]
print("pass chance:", ex3_p.round(3).tolist())
```
