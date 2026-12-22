"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 34: Causal mask (decoder / GPT-style) | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S03_L34_causal-mask-decoder-gpt-style_lab_solution.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: Build the mask
# Build the causal mask for 3 tokens with np.triu and k equal to 1, as
# booleans. Print it as zeros and ones, then print how many positions it
# hides.
# Expected output:
#   [[0 1 1]
#    [0 0 1]
#    [0 0 0]]
#   hidden positions: 3
# ======================================================================
print("--- Exercise 1 ---")
ex1_mask = np.triu(np.ones((3, 3)), k=1).astype(bool)
print(ex1_mask.astype(int))
print("hidden positions:", int(ex1_mask.sum()))


# ======================================================================
# Exercise 2: Masked softmax
# Write causal_softmax for a table of scores: copy the scores, set the
# future positions to minus infinity, then do a row softmax. Apply it to
# a 4 by 4 table of zeros and print the weights rounded to 2 places.
# Expected output:
#   [[1.   0.   0.   0.  ]
#    [0.5  0.5  0.   0.  ]
#    [0.33 0.33 0.33 0.  ]
#    [0.25 0.25 0.25 0.25]]
# ======================================================================
print("--- Exercise 2 ---")
def causal_softmax(scores):
    n = scores.shape[0]
    s = scores.copy()
    s[np.triu(np.ones((n, n)), k=1).astype(bool)] = -np.inf
    w = np.exp(s - s.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)

print(causal_softmax(np.zeros((4, 4))).round(2))


# ======================================================================
# Exercise 3: No peeking
# Compute causal attention outputs for 4 tokens. Then change the value
# vector of the last token to 100 and recompute. Print whether the
# outputs of tokens 0 to 2 changed, and whether token 3 changed.
# Expected output:
#   tokens 0-2 unchanged: True
#   token 3 unchanged: False
# ======================================================================
print("--- Exercise 3 ---")
ex3_rng = np.random.default_rng(7)
ex3_Q = ex3_rng.normal(size=(4, 3)); ex3_K = ex3_rng.normal(size=(4, 3))
ex3_V = ex3_rng.normal(size=(4, 3))
ex3_w = causal_softmax(ex3_Q @ ex3_K.T / np.sqrt(3))
ex3_out1 = ex3_w @ ex3_V
ex3_V2 = ex3_V.copy(); ex3_V2[3] = 100.0
ex3_out2 = ex3_w @ ex3_V2
print("tokens 0-2 unchanged:", bool(np.allclose(ex3_out1[:3], ex3_out2[:3])))
print("token 3 unchanged:", bool(np.allclose(ex3_out1[3], ex3_out2[3])))
