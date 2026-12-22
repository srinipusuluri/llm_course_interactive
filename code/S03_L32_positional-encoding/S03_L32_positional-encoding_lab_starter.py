"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 32: Positional encoding | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S03_L32_positional-encoding_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: The wavelengths
# For d_model 8, compute the divisor ten thousand to the power of 2
# times i integer-divided by 2, over d_model, for every dimension i.
# Print the divisors as whole numbers, then the angles for position 3
# rounded to 3 places.
# Expected output:
#   divisors: [1, 1, 10, 10, 100, 100, 1000, 1000]
#   angles at position 3: [3.0, 3.0, 0.3, 0.3, 0.03, 0.03, 0.003, 0.003]
# ======================================================================
print("--- Exercise 1 ---")
ex1_d_model = 8
ex1_i = np.arange(ex1_d_model)
# TODO: ex1_den = np.power(10000, (2 * (ex1_i // 2)) / ex1_d_model)
# print("divisors:", [round(float(x)) for x in ex1_den])
# print("angles at position 3:", [round(float(x), 3) for x in 3 / ex1_den])


# ======================================================================
# Exercise 2: Your own encoding
# Write positional_encoding, taking seq_len and d_model, with sine in
# the even columns and cosine in the odd columns. Build it for 3
# positions and 4 dimensions, then print its shape and the table rounded
# to 2 places.
# Expected output:
#   (3, 4)
#   [[ 0.    1.    0.    1.  ]
#    [ 0.84  0.54  0.01  1.  ]
#    [ 0.91 -0.42  0.02  1.  ]]
# ======================================================================
print("--- Exercise 2 ---")
def positional_encoding(seq_len, d_model):
    pe = np.zeros((seq_len, d_model))
    # TODO: pos = column of positions, i = row of dimensions
    # TODO: angle = pos / 10000 ** (2 * (i // 2) / d_model)
    # TODO: even columns = sin(angle), odd columns = cos(angle)
    return pe

ex2_pe = positional_encoding(3, 4)
print(ex2_pe.shape)
# print(ex2_pe.round(2))


# ======================================================================
# Exercise 3: Dog bites man
# Stack toy embeddings for dog bites man and for man bites dog. Check
# whether dog looks the same in both sentences, first without and then
# with the positional encoding added. Print both dog rows with
# positions.
# Expected output:
#   dog alike without positions: True
#   dog alike with positions: False
#   dog at position 0: [1.  1.  0.5 1. ]
#   dog at position 2: [ 1.91 -0.42  0.52  1.  ]
# ======================================================================
print("--- Exercise 3 ---")
ex3_emb = {"dog": np.array([1.0, 0.0, 0.5, 0.0]),
           "bites": np.array([0.0, 1.0, 0.0, 0.5]),
           "man": np.array([0.5, 0.5, 1.0, 0.0])}
ex3_s1 = np.array([ex3_emb[w] for w in ["dog", "bites", "man"]])
ex3_s2 = np.array([ex3_emb[w] for w in ["man", "bites", "dog"]])
ex3_pe = positional_encoding(3, 4)
print("dog alike without positions:", bool(np.allclose(ex3_s1[0], ex3_s2[2])))
# TODO: ex3_in1 = ex3_s1 + ex3_pe and ex3_in2 = ex3_s2 + ex3_pe
# TODO: print whether row 0 of ex3_in1 and row 2 of ex3_in2 are still alike
# TODO: print both rows rounded to 2 places
