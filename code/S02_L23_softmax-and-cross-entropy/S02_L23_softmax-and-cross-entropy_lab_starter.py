"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 23: Softmax & cross-entropy | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S02_L23_softmax-and-cross-entropy_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: Your own softmax
# Write softmax, taking an array z: subtract the max, take np.exp,
# divide by the sum. Apply it to the logits 1, 2 and 3 and print the
# probabilities rounded to 3 places.
# Expected output:
#   probabilities: [0.09  0.245 0.665]
# ======================================================================
print("--- Exercise 1 ---")
def softmax(z):
    # TODO: subtract z.max(), take np.exp, divide by the sum
    return z

ex1_probs = softmax(np.array([1.0, 2.0, 3.0]))
# print("probabilities:", ex1_probs.round(3))


# ======================================================================
# Exercise 2: Why subtract the max?
# Try the logits 1000, 1001 and 1002. First do softmax the naive way,
# without subtracting the max, and print it. Then use your stable
# softmax. The naive way overflows; the stable way gives the same answer
# as exercise 1.
# Expected output:
#   naive : [nan nan nan]
#   stable: [0.09  0.245 0.665]
# ======================================================================
print("--- Exercise 2 ---")
ex2_big = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over="ignore", invalid="ignore"):  # hide overflow warnings
    # TODO: ex2_naive = np.exp(ex2_big) / np.exp(ex2_big).sum()
    ex2_naive = None
print("naive :", ex2_naive)
# print("stable:", softmax(ex2_big).round(3))


# ======================================================================
# Exercise 3: Loss over a batch
# Three examples, each with logits for 3 classes, have true classes 0, 2
# and 0. For each one print the probability of its true class and its
# cross-entropy loss, then print the mean loss rounded to 3 places.
# Expected output:
#   class 0: prob 0.786  loss 0.241
#   class 2: prob 0.896  loss 0.110
#   class 0: prob 0.329  loss 1.112
#   mean loss: 0.488
# ======================================================================
print("--- Exercise 3 ---")
ex3_logits = np.array([[2.0, 0.5, -1.0], [0.2, 0.1, 3.0], [1.0, 1.2, 0.8]])
ex3_targets = [0, 2, 0]
ex3_losses = []
for ex3_row, ex3_t in zip(ex3_logits, ex3_targets):
    # TODO: ex3_p = softmax(ex3_row); append -np.log(ex3_p[ex3_t]) to ex3_losses
    # print(f"class {ex3_t}: prob {ex3_p[ex3_t]:.3f}  loss {ex3_losses[-1]:.3f}")
    pass
# print("mean loss:", round(float(np.mean(ex3_losses)), 3))
