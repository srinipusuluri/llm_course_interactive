"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 37: A tiny language model (bigram) | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S03_L37_a-tiny-language-model-bigram_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""
from collections import defaultdict, Counter


# ======================================================================
# Exercise 1: Count the bigrams
# Use the text: i like tea, full stop, i like cake, full stop, you like
# tea, full stop. Count which word follows which, then print the sorted
# counts after like and after the full stop.
# Expected output:
#   after 'like': [('cake', 1), ('tea', 2)]
#   after '.': [('i', 1), ('you', 1)]
# ======================================================================
print("--- Exercise 1 ---")
ex1_words = "i like tea . i like cake . you like tea .".split()
ex1_counts = defaultdict(Counter)
# TODO: for each adjacent pair (zip), add 1 to ex1_counts[first][second]
print("after 'like':", sorted(ex1_counts["like"].items()))
print("after '.':", sorted(ex1_counts["."].items()))


# ======================================================================
# Exercise 2: Counts to probabilities
# Write next_probs, taking the counts and a word, which divides each
# count by the total for that word and returns the chances rounded to 3
# places, in sorted order. Print the chances after like and after i.
# Expected output:
#   P(next | like): {'cake': 0.333, 'tea': 0.667}
#   P(next | i): {'like': 1.0}
# ======================================================================
print("--- Exercise 2 ---")
def next_probs(counts, word):
    # TODO: total = sum of counts[word]; return {w: round(c / total, 3) ...} sorted by w
    return {}

print("P(next | like):", next_probs(ex1_counts, "like"))
print("P(next | i):", next_probs(ex1_counts, "i"))


# ======================================================================
# Exercise 3: Greedy generation
# Build bigram counts for the new text in the file. Starting from the,
# always pick the most common next word, with ties going to the word
# seen first. Generate 6 more words and print the sentence. Why does it
# repeat?
# Expected output:
#   the sun is hot . the sun
# ======================================================================
print("--- Exercise 3 ---")
ex3_words = "the sun is hot . the sun is bright . the moon is cold .".split()
ex3_counts = defaultdict(Counter)
# TODO: count the bigrams of ex3_words into ex3_counts
ex3_word, ex3_out = "the", ["the"]
# TODO: 6 times: ex3_word = ex3_counts[ex3_word].most_common(1)[0][0]; append it
# print(" ".join(ex3_out))
