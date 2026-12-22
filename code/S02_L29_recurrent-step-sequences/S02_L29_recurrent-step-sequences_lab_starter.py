"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 29: Recurrent step (sequences) | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S02_L29_recurrent-step-sequences_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: One step by hand
# A tiny RNN with one number of memory. The input is 2, the previous
# hidden state is 0.5, the input weight is 0.3, the memory weight is
# -0.4 and the bias is 0.1. Compute the new hidden state with np.tanh.
# Expected output:
#   new hidden state: 0.462
# ======================================================================
print("--- Exercise 1 ---")
ex1_x, ex1_h_prev = 2.0, 0.5
ex1_wx, ex1_wh, ex1_b = 0.3, -0.4, 0.1
# TODO: ex1_h = np.tanh(ex1_wx * ex1_x + ex1_wh * ex1_h_prev + ex1_b)
# print("new hidden state:", round(float(ex1_h), 3))


# ======================================================================
# Exercise 2: Watch memory fade
# Feed the sequence 1, 0, 0, 0, 0 into a one-number RNN with input
# weight 1, memory weight 0.5 and no bias, starting from h of 0. Print h
# after every step and watch the first input fade.
# Expected output:
#   t=1  h=0.762
#   t=2  h=0.363
#   t=3  h=0.180
#   t=4  h=0.090
#   t=5  h=0.045
# ======================================================================
print("--- Exercise 2 ---")
ex2_h = 0.0
for ex2_t, ex2_x in enumerate([1.0, 0.0, 0.0, 0.0, 0.0], 1):
    # TODO: ex2_h = np.tanh(1.0 * ex2_x + 0.5 * ex2_h)
    print(f"t={ex2_t}  h={float(ex2_h):.3f}")


# ======================================================================
# Exercise 3: Order matters
# Write rnn, taking a sequence and the weights, that runs the lesson's
# loop and returns the final hidden state. Run it on a seeded 6-step
# sequence, then on the same steps reversed, and print both final
# states.
# Expected output:
#   forward order : [ 0.915 -0.663  0.517]
#   reversed order: [-0.352  0.216 -0.541]
# ======================================================================
print("--- Exercise 3 ---")
def rnn(sequence, Wx, Wh, b):
    h = np.zeros(Wh.shape[0])
    # TODO: for each x_t in sequence: h = np.tanh(x_t @ Wx + h @ Wh + b)
    return h

ex3_rng = np.random.default_rng(3)
ex3_Wx = ex3_rng.normal(size=(2, 3)) * 0.5
ex3_Wh = ex3_rng.normal(size=(3, 3)) * 0.5
ex3_b = np.zeros(3)
ex3_seq = ex3_rng.normal(size=(6, 2))
print("forward order :", rnn(ex3_seq, ex3_Wx, ex3_Wh, ex3_b).round(3))
print("reversed order:", rnn(ex3_seq[::-1], ex3_Wx, ex3_Wh, ex3_b).round(3))
