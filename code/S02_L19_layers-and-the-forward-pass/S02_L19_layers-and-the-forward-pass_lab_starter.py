"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 19: Layers & the forward pass | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S02_L19_layers-and-the-forward-pass_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: Predict the shape
# A batch of 6 samples with 4 features goes through a layer with 3
# neurons. Make X as a 6 by 4 array of ones and W as a 4 by 3 array of
# ones, multiply them and print the output shape.
# Expected output:
#   output shape: (6, 3)
# ======================================================================
print("--- Exercise 1 ---")
ex1_X = np.ones((6, 4))
ex1_W = np.ones((4, 3))
# TODO: ex1_out = ex1_X @ ex1_W, then print its shape
# print("output shape:", ex1_out.shape)


# ======================================================================
# Exercise 2: One hidden layer
# Two samples go through a ReLU layer with three neurons. The weights
# and biases are given. Compute the hidden layer, the ReLU of X times W
# plus b, and print it.
# Expected output:
#   [[1.   0.5  0.  ]
#    [0.   1.75 0.  ]]
# ======================================================================
print("--- Exercise 2 ---")
ex2_X = np.array([[1.0, 2.0], [-1.0, 0.5]])
ex2_W = np.array([[0.5, -1.0, 1.0], [0.25, 0.5, -1.0]])
ex2_b = np.array([0.0, 0.5, 0.25])
# TODO: ex2_h = np.maximum(0, ex2_X @ ex2_W + ex2_b), then print(ex2_h)


# ======================================================================
# Exercise 3: A forward function
# Write forward, taking X, W1, b1, W2 and b2, that returns a ReLU hidden
# layer followed by a linear output layer. Run it on the seeded data
# given, then print the output shape and the outputs rounded to 3
# places.
# Expected output:
#   output shape: (3, 1)
#   [[ 0.   ]
#    [-0.094]
#    [-0.047]]
# ======================================================================
print("--- Exercise 3 ---")
def forward(X, W1, b1, W2, b2):
    # TODO: h = ReLU of X @ W1 + b1; return h @ W2 + b2
    return np.zeros((X.shape[0], W2.shape[1]))

ex3_rng = np.random.default_rng(42)
ex3_X = ex3_rng.normal(size=(3, 2))
ex3_W1 = ex3_rng.normal(size=(2, 4)) * 0.5
ex3_W2 = ex3_rng.normal(size=(4, 1)) * 0.5
ex3_out = forward(ex3_X, ex3_W1, np.zeros(4), ex3_W2, np.zeros(1))
print("output shape:", ex3_out.shape)
# TODO: print(ex3_out.round(3)) once forward works
