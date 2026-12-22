# Lab for Lecture 8: Confusion matrix, precision & recall

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L08_confusion-matrix-precision-and-recall_lab_starter.py` (fill in the TODOs) and `S01_L08_confusion-matrix-precision-and-recall_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
```

## Exercise 1: Count the four outcomes

Count the true positives, false positives, false negatives and true negatives yourself with NumPy, by comparing the actual and predicted arrays. Then print scikit-learn's confusion matrix to check.

**Starter code**

```python
ex1_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
ex1_pred = np.array([1, 0, 1, 1, 1, 0, 0, 0, 1, 0])
# TODO: ex1_tp = number of places where true is 1 and pred is 1 (use np.sum)
# TODO: ex1_fp, ex1_fn, ex1_tn the same way
# print("TP", ex1_tp, "FP", ex1_fp, "FN", ex1_fn, "TN", ex1_tn)
# print(confusion_matrix(ex1_true, ex1_pred).tolist())
```

**Expected output**

```text
TP 3 FP 2 FN 1 TN 4
[[4, 2], [1, 3]]
```

## Exercise 2: Precision and recall

Using your four counts from exercise 1, compute precision and recall with the formulas. Print them rounded to 3 places next to the values from precision_score and recall_score.

**Starter code**

```python
# TODO: ex2_precision = TP divided by (TP plus FP)
# TODO: ex2_recall = TP divided by (TP plus FN)
# print("precision:", round(ex2_precision, 3),
#       round(float(precision_score(ex1_true, ex1_pred)), 3))
# print("recall   :", round(ex2_recall, 3),
#       round(float(recall_score(ex1_true, ex1_pred)), 3))
```

**Expected output**

```text
precision: 0.6 0.6
recall   : 0.75 0.75
```

## Exercise 3: F1 and the accuracy trap

First compute F1 from your precision and recall. Then score a lazy model that always predicts 0 on data with 18 negatives and 2 positives: print its accuracy and its recall.

**Starter code**

```python
# TODO: ex3_f1 = 2 * precision * recall / (precision + recall)
# print("f1:", round(ex3_f1, 3), round(float(f1_score(ex1_true, ex1_pred)), 3))
ex3_true = np.array([0] * 18 + [1] * 2)
ex3_lazy = np.zeros(20, dtype=int)   # always predicts 0
# TODO: print accuracy_score and recall_score for ex3_true vs ex3_lazy
```

**Expected output**

```text
f1: 0.667 0.667
lazy accuracy: 0.9
lazy recall  : 0.0
```

---

## Solutions

### Exercise 1: Count the four outcomes

```python
ex1_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
ex1_pred = np.array([1, 0, 1, 1, 1, 0, 0, 0, 1, 0])
ex1_tp = int(np.sum((ex1_true == 1) & (ex1_pred == 1)))
ex1_fp = int(np.sum((ex1_true == 0) & (ex1_pred == 1)))
ex1_fn = int(np.sum((ex1_true == 1) & (ex1_pred == 0)))
ex1_tn = int(np.sum((ex1_true == 0) & (ex1_pred == 0)))
print("TP", ex1_tp, "FP", ex1_fp, "FN", ex1_fn, "TN", ex1_tn)
print(confusion_matrix(ex1_true, ex1_pred).tolist())
```

### Exercise 2: Precision and recall

```python
ex2_precision = ex1_tp / (ex1_tp + ex1_fp)
ex2_recall = ex1_tp / (ex1_tp + ex1_fn)
print("precision:", round(ex2_precision, 3),
      round(float(precision_score(ex1_true, ex1_pred)), 3))
print("recall   :", round(ex2_recall, 3),
      round(float(recall_score(ex1_true, ex1_pred)), 3))
```

### Exercise 3: F1 and the accuracy trap

```python
ex3_f1 = 2 * ex2_precision * ex2_recall / (ex2_precision + ex2_recall)
print("f1:", round(ex3_f1, 3), round(float(f1_score(ex1_true, ex1_pred)), 3))
ex3_true = np.array([0] * 18 + [1] * 2)
ex3_lazy = np.zeros(20, dtype=int)   # always predicts 0
print("lazy accuracy:", float(accuracy_score(ex3_true, ex3_lazy)))
print("lazy recall  :", float(recall_score(ex3_true, ex3_lazy)))
```
