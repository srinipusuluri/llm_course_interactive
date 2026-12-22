"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 39: Perplexity | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S03_L39_perplexity_lab_starter.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: Equal choices
# Write a perplexity function that returns e to the average negative log
# of the probabilities. A model gives the correct token probability 0.25
# at all 5 steps. Print its perplexity rounded to 2 places.
# Expected output:
#   p = 0.25 every step: 4.0
# ======================================================================
print("--- Exercise 1 ---")
def perplexity(p):
    # TODO: return float(np.exp(-np.mean(np.log(p))))
    return 0.0

ex1_p = np.array([0.25, 0.25, 0.25, 0.25, 0.25])
# TODO: print("p = 0.25 every step:", round(perplexity(ex1_p), 2))


# ======================================================================
# Exercise 2: Pick the better model
# Model A gives the correct tokens 0.9, 0.3, 0.8, 0.6 and 0.7. Model B
# gives 0.5 every time. Print each perplexity rounded to 2 places, then
# print which model is better, remembering that lower wins.
# Expected output:
#   model A: 1.62
#   model B: 2.0
#   better: A
# ======================================================================
print("--- Exercise 2 ---")
ex2_a = np.array([0.9, 0.3, 0.8, 0.6, 0.7])
ex2_b = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
# TODO: compute ex2_pa and ex2_pb with perplexity()
# TODO: print both, rounded to 2 places
# TODO: print("better:", "A" if ex2_pa < ex2_pb else "B")


# ======================================================================
# Exercise 3: From logits to perplexity
# A model scored 4 tokens at 3 steps, one row of logits per step. The
# correct tokens are 0, 2 and 1. Softmax each row, pick the correct
# token's probability, print them rounded to 3 places, then print the
# perplexity.
# Expected output:
#   p(correct): [0.71  0.789 0.61 ]
#   perplexity: 1.43
# ======================================================================
print("--- Exercise 3 ---")
ex3_logits = np.array([[2.0, 0.5, 0.0, -1.0],
                       [0.0, 1.0, 3.0, 0.5],
                       [1.0, 2.0, 0.0, 0.0]])
ex3_targets = np.array([0, 2, 1])
# TODO: softmax each row (subtract the row max, exp, divide by the row sum)
# TODO: ex3_p = probs[np.arange(3), ex3_targets]
# TODO: print("p(correct):", ex3_p.round(3))
# TODO: print("perplexity:", round(perplexity(ex3_p), 2))
