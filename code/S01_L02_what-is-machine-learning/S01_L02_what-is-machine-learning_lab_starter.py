"""ML, Deep Learning & LLMs: Zero to Practice
Lecture 2: What Is Machine Learning? | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Needs NumPy:  pip install numpy
Run:  python S01_L02_what-is-machine-learning_lab_starter.py
"""

# ======================================================================
# Exercise 1: Learn a new rule
# These examples follow a hidden rule. Use np.polyfit to learn w and
# b, then predict y for x = 8.
# Expected output:
#   learned w=3.00, b=-2.00
#   prediction for x=8: 22.0
# ======================================================================
print("--- Exercise 1 ---")
import numpy as np
x = np.array([0, 1, 2, 3, 4, 5])
y = np.array([-2, 1, 4, 7, 10, 13])
# TODO: write your code here

# ======================================================================
# Exercise 2: Celsius to Fahrenheit
# Learn the conversion from five temperature pairs, then predict 25 °C
# and 100 °C.
# Expected output:
#   learned rule: F = 1.80 * C + 32.00
#   25 C -> 77.0 F
#   100 C -> 212.0 F
# ======================================================================
print("--- Exercise 2 ---")
import numpy as np
celsius    = np.array([0, 10, 20, 30, 40])
fahrenheit = np.array([32, 50, 68, 86, 104])
# TODO: write your code here

# ======================================================================
# Exercise 3: Real data is noisy
# Fit hours studied against test scores, predict the score for 8
# hours, then print the mean absolute error on the training data.
# Expected output:
#   learned w=4.37, b=47.20
#   predicted score for 8 hours: 82.2
#   mean absolute error: 0.69
# ======================================================================
print("--- Exercise 3 ---")
import numpy as np
hours  = np.array([1, 2, 3, 4, 5, 6])
scores = np.array([52, 55, 61, 64, 70, 73])
# TODO: write your code here

