"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 20: Loss functions | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S02_L20_loss-functions_lab_solution.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: MSE and MAE
# True prices are 10, 12, 8 and 15. Predictions are 11, 12, 5 and 14.
# Print the mean squared error and the mean absolute error, the average
# of the absolute errors.
# Expected output:
#   MSE: 2.75
#   MAE: 1.25
# ======================================================================
print("--- Exercise 1 ---")
ex1_true = np.array([10.0, 12.0, 8.0, 15.0])
ex1_pred = np.array([11.0, 12.0, 5.0, 14.0])
ex1_mse = np.mean((ex1_true - ex1_pred) ** 2)
ex1_mae = np.mean(np.abs(ex1_true - ex1_pred))
print("MSE:", float(ex1_mse))
print("MAE:", float(ex1_mae))


# ======================================================================
# Exercise 2: A BCE function
# Write bce, taking labels y and probabilities p, that returns the
# binary cross-entropy as a float. Use it on labels 1, 1, 0, 0 and
# probabilities 0.8, 0.7, 0.1, 0.4, and print it rounded to 4 places.
# Expected output:
#   BCE: 0.299
# ======================================================================
print("--- Exercise 2 ---")
def bce(y, p):
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

ex2_y = np.array([1, 1, 0, 0])
ex2_p = np.array([0.8, 0.7, 0.1, 0.4])
print("BCE:", round(bce(ex2_y, ex2_p), 4))


# ======================================================================
# Exercise 3: Confidence has a price
# For a model that says 0.5, 0.9 and then 0.99, use your bce function to
# print the loss when the true label is 1 and when it is 0, each to 3
# places. Watch the wrong-answer loss explode.
# Expected output:
#   p=0.5: loss if y=1 0.693, if y=0 0.693
#   p=0.9: loss if y=1 0.105, if y=0 2.303
#   p=0.99: loss if y=1 0.010, if y=0 4.605
# ======================================================================
print("--- Exercise 3 ---")
for ex3_p in (0.5, 0.9, 0.99):
    ex3_right = bce(np.array([1]), np.array([ex3_p]))
    ex3_wrong = bce(np.array([0]), np.array([ex3_p]))
    print(f"p={ex3_p}: loss if y=1 {ex3_right:.3f}, if y=0 {ex3_wrong:.3f}")
