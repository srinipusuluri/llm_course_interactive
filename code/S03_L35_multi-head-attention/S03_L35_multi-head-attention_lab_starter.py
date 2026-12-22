"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 35: Multi-head attention | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S03_L35_multi-head-attention_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: Dims per head
# For three model sizes, 8 with 2 heads, 768 with 12 heads, and 4096
# with 32 heads, print how many dimensions each head gets, using integer
# division.
# Expected output:
#   d_model 8, 2 heads -> 4 dims per head
#   d_model 768, 12 heads -> 64 dims per head
#   d_model 4096, 32 heads -> 128 dims per head
# ======================================================================
print("--- Exercise 1 ---")
for ex1_d_model, ex1_heads in [(8, 2), (768, 12), (4096, 32)]:
    # TODO: print f"d_model {ex1_d_model}, {ex1_heads} heads -> {...} dims per head"
    pass


# ======================================================================
# Exercise 2: Split and merge
# Write split_heads and merge_heads with reshape and transpose. Split
# the 2 by 6 matrix of the numbers 0 to 11 into 3 heads. Print the
# shape, head 0 as a list, and whether merging gives back the original.
# Expected output:
#   split shape: (3, 2, 2)
#   head 0: [[0, 1], [6, 7]]
#   merged back equals X: True
# ======================================================================
print("--- Exercise 2 ---")
def split_heads(M, heads):
    n, d_model = M.shape
    # TODO: return M.reshape(n, heads, d_model // heads).transpose(1, 0, 2)
    return M

def merge_heads(H):
    # TODO: heads, n, dh = H.shape; return H.transpose(1, 0, 2).reshape(n, heads * dh)
    return H

ex2_X = np.arange(12).reshape(2, 6)
ex2_H = split_heads(ex2_X, 3)
print("split shape:", ex2_H.shape)
# print("head 0:", ex2_H[0].tolist())
# print("merged back equals X:", bool(np.array_equal(merge_heads(ex2_H), ex2_X)))


# ======================================================================
# Exercise 3: Two heads, two views
# Take 3 random tokens of 4 dimensions and split them into 2 heads,
# using the tokens as Q, K and V. Run attention in every head, print
# each head's weights rounded to 2 places, and the merged output shape.
# Expected output:
#   attention shape: (2, 3, 3)
#   head 0 weights:
#   [[0.34 0.31 0.35]
#    [0.29 0.42 0.29]
#    [0.17 0.15 0.69]]
#   head 1 weights:
#   [[0.33 0.48 0.19]
#    [0.22 0.71 0.07]
#    [0.29 0.22 0.5 ]]
#   output shape: (3, 4)
# ======================================================================
print("--- Exercise 3 ---")
def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

ex3_rng = np.random.default_rng(0)
ex3_X = ex3_rng.normal(size=(3, 4))
ex3_H = split_heads(ex3_X, 2)
# TODO: ex3_att = softmax(ex3_H @ ex3_H.transpose(0, 2, 1) / np.sqrt(2))
# TODO: ex3_out = merge_heads(ex3_att @ ex3_H)
# TODO: print the attention shape, each head's weights (round 2), the output shape
