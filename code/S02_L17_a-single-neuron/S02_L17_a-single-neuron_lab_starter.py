"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 17: A single neuron | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S02_L17_a-single-neuron_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: Your own neuron
# Use inputs 1.0 and 2.0, weights 0.5 and -0.25, and a bias of 0.1.
# Compute the weighted sum z with np.dot and print it rounded to 2
# places.
# Expected output:
#   z = 0.1
# ======================================================================
print("--- Exercise 1 ---")
ex1_x = np.array([1.0, 2.0])
ex1_w = np.array([0.5, -0.25])
ex1_b = 0.1
# TODO: compute ex1_z = weighted sum + bias, then print it rounded to 2 places
# print("z =", round(ex1_z, 2))


# ======================================================================
# Exercise 2: A sigmoid function
# Write a sigmoid(z) function that returns one divided by one plus e to
# the minus z. Print the sigmoid of -2, 0 and 2, each rounded to 3
# places.
# Expected output:
#   -2 -> 0.119
#   0 -> 0.5
#   2 -> 0.881
# ======================================================================
print("--- Exercise 2 ---")
def sigmoid(z):
    # TODO: return 1 / (1 + np.exp(-z))
    return 0.0

# TODO: print sigmoid(-2), sigmoid(0) and sigmoid(2), rounded to 3 places


# ======================================================================
# Exercise 3: Three neurons at once
# Three neurons share the inputs 2.0 and 1.0. Their weights are stacked
# as rows of a 3 by 2 matrix, with biases 0, 1 and -1. Compute all three
# at once with a matrix product, apply the sigmoid and print them
# rounded to 3 places.
# Expected output:
#   outputs: [0.731 0.924 0.269]
# ======================================================================
print("--- Exercise 3 ---")
ex3_W = np.array([[1.0, -1.0], [0.5, 0.5], [-1.0, 2.0]])
ex3_b = np.array([0.0, 1.0, -1.0])
ex3_x = np.array([2.0, 1.0])
# TODO: ex3_out = sigmoid(ex3_W @ ex3_x + ex3_b), then print ex3_out.round(3)
