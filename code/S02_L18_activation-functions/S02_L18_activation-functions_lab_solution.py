"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 18: Activation functions | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S02_L18_activation-functions_lab_solution.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: ReLU by hand
# Make an array with the inputs -3, -1, 0, 1.5 and 4. Apply ReLU with
# np.maximum and print the result.
# Expected output:
#   relu: [0.  0.  0.  1.5 4. ]
# ======================================================================
print("--- Exercise 1 ---")
ex1_x = np.array([-3.0, -1.0, 0.0, 1.5, 4.0])
ex1_relu = np.maximum(0, ex1_x)
print("relu:", ex1_relu)


# ======================================================================
# Exercise 2: Leaky ReLU and tanh
# Write leaky_relu, taking z and alpha, that keeps positives and
# multiplies negatives by alpha, which is 0.1 by default. Use np.where.
# Print it for the same five inputs, then print tanh of them rounded to
# 3 places.
# Expected output:
#   leaky: [-0.3 -0.1  0.   1.5  4. ]
#   tanh : [-0.995 -0.762  0.     0.905  0.999]
# ======================================================================
print("--- Exercise 2 ---")
def leaky_relu(z, alpha=0.1):
    return np.where(z > 0, z, alpha * z)

ex2_x = np.array([-3.0, -1.0, 0.0, 1.5, 4.0])
print("leaky:", leaky_relu(ex2_x))
print("tanh :", np.tanh(ex2_x).round(3))


# ======================================================================
# Exercise 3: Layers collapse without it
# Push the input 1, 2 through two linear layers given as matrices. Then
# merge the two matrices into one and compare. Finally put a ReLU
# between the layers and see the answer change.
# Expected output:
#   two linear layers: [-2.]
#   one merged layer : [-2.]
#   with ReLU between: [1.]
# ======================================================================
print("--- Exercise 3 ---")
ex3_W1 = np.array([[1.0, -2.0], [-1.0, 1.0]])
ex3_W2 = np.array([[1.0, 1.0]])
ex3_x = np.array([1.0, 2.0])
ex3_two = ex3_W2 @ (ex3_W1 @ ex3_x)
ex3_one = (ex3_W2 @ ex3_W1) @ ex3_x
ex3_relu = ex3_W2 @ np.maximum(0, ex3_W1 @ ex3_x)
print("two linear layers:", ex3_two)
print("one merged layer :", ex3_one)
print("with ReLU between:", ex3_relu)
