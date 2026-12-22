"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 13: Feature scaling | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S01_L13_feature-scaling_lab_starter.py
Needs: Python 3.10+, numpy and scikit-learn
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


# ======================================================================
# Exercise 1: Standardize by hand
# Take the values 10, 20, 30 and 40. Print their mean and standard
# deviation, then standardize them yourself: subtract the mean, divide
# by the standard deviation, and print the result rounded to 3 places.
# Expected output:
#   mean: 25.0 std: 11.18
#   scaled: [-1.342 -0.447  0.447  1.342]
# ======================================================================
print("--- Exercise 1 ---")
ex1_x = np.array([10.0, 20.0, 30.0, 40.0])
# TODO: print("mean:", float(ex1_x.mean()), "std:", round(float(ex1_x.std()), 3))
# TODO: ex1_z = (ex1_x - mean) / std
# print("scaled:", ex1_z.round(3))


# ======================================================================
# Exercise 2: Height and salary
# Four people with height in centimeters and yearly salary. Fit a
# StandardScaler, print the learned means rounded to 1 place and
# standard deviations rounded to 1 place, then the scaled table rounded
# to 2 places.
# Expected output:
#   means: [  165. 60000.]
#   stds : [  11.2 9354.1]
#   [[-1.34 -1.07]
#    [-0.45  0.  ]
#    [ 0.45 -0.53]
#    [ 1.34  1.6 ]]
# ======================================================================
print("--- Exercise 2 ---")
ex2_X = np.array([[150, 50000], [160, 60000], [170, 55000], [180, 75000]], dtype=float)
# TODO: ex2_scaler = StandardScaler().fit(ex2_X)
# print("means:", ex2_scaler.mean_.round(1))
# print("stds :", ex2_scaler.scale_.round(1))
# print(ex2_scaler.transform(ex2_X).round(2))


# ======================================================================
# Exercise 3: Fit on train only
# Fit a scaler on the training values 1 to 5 only. Print the training
# mean and standard deviation, then transform the test values 3 and 7
# with that same scaler and print them rounded to 3 places.
# Expected output:
#   train mean: 3.0 train std: 1.414
#   test scaled: [0.    2.828]
# ======================================================================
print("--- Exercise 3 ---")
ex3_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
ex3_test = np.array([[3.0], [7.0]])
# TODO: fit ex3_scaler on ex3_train only
# print("train mean:", float(ex3_scaler.mean_[0]), "train std:", round(float(ex3_scaler.scale_[0]), 3))
# print("test scaled:", ex3_scaler.transform(ex3_test).ravel().round(3))
