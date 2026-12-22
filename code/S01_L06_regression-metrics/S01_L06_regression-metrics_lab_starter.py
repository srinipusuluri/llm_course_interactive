"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 6: Regression metrics | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S01_L06_regression-metrics_lab_starter.py
Needs: Python 3.10+, numpy and scikit-learn
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ======================================================================
# Exercise 1: MAE by hand
# The real values are 10, 12, 15 and 20, and the predictions are 11, 12,
# 13 and 24. Compute the MAE yourself with np.abs and np.mean, then
# print it next to scikit-learn's answer.
# Expected output:
#   MAE by hand: 1.75
#   MAE sklearn: 1.75
# ======================================================================
print("--- Exercise 1 ---")
ex1_true = np.array([10.0, 12.0, 15.0, 20.0])
ex1_pred = np.array([11.0, 12.0, 13.0, 24.0])
# TODO: ex1_mae = mean of the absolute errors
# print("MAE by hand:", float(ex1_mae))
# print("MAE sklearn:", float(mean_absolute_error(ex1_true, ex1_pred)))


# ======================================================================
# Exercise 2: RMSE by hand
# Using the same values, compute the RMSE yourself: square the errors,
# take the mean, then the square root. Print it rounded to 3 places,
# then print whether it's bigger than the MAE.
# Expected output:
#   RMSE: 2.291
#   RMSE > MAE: True
# ======================================================================
print("--- Exercise 2 ---")
# TODO: ex2_rmse = square root of the mean of the squared errors
ex2_rmse = 0.0
# print("RMSE:", round(float(ex2_rmse), 3))
# print("RMSE > MAE:", bool(ex2_rmse > ex1_mae))


# ======================================================================
# Exercise 3: R squared by hand
# Compute R squared yourself as 1 minus the sum of squared errors over
# the total sum of squares around the mean. Then score a lazy model that
# always predicts the mean, using r2_score.
# Expected output:
#   R2 by hand: 0.63
#   R2 sklearn: 0.63
#   lazy R2: 0.0
# ======================================================================
print("--- Exercise 3 ---")
# TODO: ex3_ss_res = sum of (true - pred) squared
# TODO: ex3_ss_tot = sum of (true - mean of true) squared
# TODO: print 1 - ex3_ss_res / ex3_ss_tot, rounded to 3 places
ex3_lazy = np.full(4, ex1_true.mean())   # always guess the mean
# print("lazy R2:", float(r2_score(ex1_true, ex3_lazy)))
