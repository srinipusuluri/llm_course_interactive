"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 8: Confusion matrix, precision & recall | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S01_L08_confusion-matrix-precision-and-recall_lab_starter.py
Needs: Python 3.10+, numpy and scikit-learn
"""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


# ======================================================================
# Exercise 1: Count the four outcomes
# Count the true positives, false positives, false negatives and true
# negatives yourself with NumPy, by comparing the actual and predicted
# arrays. Then print scikit-learn's confusion matrix to check.
# Expected output:
#   TP 3 FP 2 FN 1 TN 4
#   [[4, 2], [1, 3]]
# ======================================================================
print("--- Exercise 1 ---")
ex1_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
ex1_pred = np.array([1, 0, 1, 1, 1, 0, 0, 0, 1, 0])
# TODO: ex1_tp = number of places where true is 1 and pred is 1 (use np.sum)
# TODO: ex1_fp, ex1_fn, ex1_tn the same way
# print("TP", ex1_tp, "FP", ex1_fp, "FN", ex1_fn, "TN", ex1_tn)
# print(confusion_matrix(ex1_true, ex1_pred).tolist())


# ======================================================================
# Exercise 2: Precision and recall
# Using your four counts from exercise 1, compute precision and recall
# with the formulas. Print them rounded to 3 places next to the values
# from precision_score and recall_score.
# Expected output:
#   precision: 0.6 0.6
#   recall   : 0.75 0.75
# ======================================================================
print("--- Exercise 2 ---")
# TODO: ex2_precision = TP divided by (TP plus FP)
# TODO: ex2_recall = TP divided by (TP plus FN)
# print("precision:", round(ex2_precision, 3),
#       round(float(precision_score(ex1_true, ex1_pred)), 3))
# print("recall   :", round(ex2_recall, 3),
#       round(float(recall_score(ex1_true, ex1_pred)), 3))


# ======================================================================
# Exercise 3: F1 and the accuracy trap
# First compute F1 from your precision and recall. Then score a lazy
# model that always predicts 0 on data with 18 negatives and 2
# positives: print its accuracy and its recall.
# Expected output:
#   f1: 0.667 0.667
#   lazy accuracy: 0.9
#   lazy recall  : 0.0
# ======================================================================
print("--- Exercise 3 ---")
# TODO: ex3_f1 = 2 * precision * recall / (precision + recall)
# print("f1:", round(ex3_f1, 3), round(float(f1_score(ex1_true, ex1_pred)), 3))
ex3_true = np.array([0] * 18 + [1] * 2)
ex3_lazy = np.zeros(20, dtype=int)   # always predicts 0
# TODO: print accuracy_score and recall_score for ex3_true vs ex3_lazy
