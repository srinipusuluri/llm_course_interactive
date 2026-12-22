"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 26: Mini-batches & epochs | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S02_L26_mini-batches-and-epochs_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import math
import numpy as np


# ======================================================================
# Exercise 1: Steps per epoch
# A dataset has 1000 examples. For batch sizes 16, 32, 64 and 100, print
# how many steps one epoch takes. Round up with math.ceil, because a
# smaller last batch still counts as a step.
# Expected output:
#   batch size  16: 63 steps per epoch
#   batch size  32: 32 steps per epoch
#   batch size  64: 16 steps per epoch
#   batch size 100: 10 steps per epoch
# ======================================================================
print("--- Exercise 1 ---")
for ex1_bs in (16, 32, 64, 100):
    # TODO: ex1_steps = math.ceil(1000 / ex1_bs)
    # print(f"batch size {ex1_bs:3}: {ex1_steps} steps per epoch")
    pass


# ======================================================================
# Exercise 2: Shuffle and slice
# Shuffle the indices 0 to 9 with a generator seeded with 0, using
# rng.permutation. Then slice them into batches of 4 and print each
# batch. The last batch is smaller.
# Expected output:
#   batch: [4 6 2 7]
#   batch: [3 5 9 0]
#   batch: [8 1]
# ======================================================================
print("--- Exercise 2 ---")
ex2_rng = np.random.default_rng(0)
# TODO: ex2_idx = ex2_rng.permutation(10)
# TODO: loop i over 0, 4, 8 and print("batch:", ex2_idx[i:i + 4])


# ======================================================================
# Exercise 3: Mini-batch SGD
# 100 noisy points come from the line y equals minus 2 x plus 1. Train w
# and b from zero with batches of 10, learning rate 0.1, for 10 epochs,
# shuffling every epoch. Print w and b to 3 places.
# Expected output:
#   after 10 epochs: w=-2.011 b=0.983
# ======================================================================
print("--- Exercise 3 ---")
ex3_rng = np.random.default_rng(7)
ex3_X = ex3_rng.uniform(-1, 1, 100)
ex3_y = -2 * ex3_X + 1 + ex3_rng.normal(0, 0.1, 100)
ex3_w, ex3_b, ex3_lr, ex3_bs = 0.0, 0.0, 0.1, 10
for ex3_epoch in range(1, 11):
    ex3_idx = ex3_rng.permutation(100)
    for ex3_i in range(0, 100, ex3_bs):
        ex3_j = ex3_idx[ex3_i:ex3_i + ex3_bs]
        # TODO: ex3_err = prediction - target on this batch
        # TODO: update ex3_w and ex3_b with the mean gradients
print(f"after 10 epochs: w={ex3_w:.3f} b={ex3_b:.3f}")
