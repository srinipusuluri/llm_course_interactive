"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 30: Tokenization | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S03_L30_tokenization_lab_solution.py
Needs: Python 3.10+ (standard library only)
"""
from collections import Counter


# ======================================================================
# Exercise 1: Count the pairs
# Split the words hug, pug, hug and bug into characters. Count every
# adjacent pair with a Counter, then print how many different pairs
# there are and the most common pair with its count.
# Expected output:
#   distinct pairs: 4
#   most common: ('u', 'g') seen 4 times
# ======================================================================
print("--- Exercise 1 ---")
ex1_words = [list(w) for w in "hug pug hug bug".split()]
ex1_pairs = Counter()
for ex1_w in ex1_words:
    for ex1_a, ex1_b in zip(ex1_w, ex1_w[1:]):
        ex1_pairs[(ex1_a, ex1_b)] += 1
ex1_best, ex1_n = ex1_pairs.most_common(1)[0]
print("distinct pairs:", len(ex1_pairs))
print("most common:", ex1_best, "seen", ex1_n, "times")


# ======================================================================
# Exercise 2: Merge one word
# Write merge_word, which takes one word as a list of symbols and a
# pair, and glues every occurrence of that pair into one symbol. Test it
# on hugs with the pair u and g, and on the symbols a, b, a, b with the
# pair a and b.
# Expected output:
#   ['h', 'ug', 's']
#   ['ab', 'ab']
# ======================================================================
print("--- Exercise 2 ---")
def merge_word(symbols, pair):
    new, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            new.append(symbols[i] + symbols[i + 1]); i += 2
        else:
            new.append(symbols[i]); i += 1
    return new

print(merge_word(list("hugs"), ("u", "g")))
print(merge_word(list("abab"), ("a", "b")))


# ======================================================================
# Exercise 3: Tokens to IDs
# Run 3 BPE merges on the text hug hug hug pug pugs bug, with an end
# marker on every word. Then give each final token an ID in sorted
# order, and print the tokens and IDs for hug and for pugs.
# Expected output:
#   merge 1: ('u', 'g')
#   merge 2: ('ug', '_')
#   merge 3: ('h', 'ug_')
#   ['hug_'] -> [2]
#   ['p', 'ug', 's', '_'] -> [3, 5, 4, 0]
# ======================================================================
print("--- Exercise 3 ---")
ex3_words = [list(w) + ["_"] for w in "hug hug hug pug pugs bug".split()]
for ex3_step in range(1, 4):
    ex3_pairs = Counter()
    for ex3_w in ex3_words:
        for ex3_a, ex3_b in zip(ex3_w, ex3_w[1:]):
            ex3_pairs[(ex3_a, ex3_b)] += 1
    ex3_pair = ex3_pairs.most_common(1)[0][0]
    ex3_words = [merge_word(ex3_w, ex3_pair) for ex3_w in ex3_words]
    print(f"merge {ex3_step}: {ex3_pair}")
ex3_vocab = sorted({t for ex3_w in ex3_words for t in ex3_w})
ex3_ids = {t: i for i, t in enumerate(ex3_vocab)}
for ex3_w in (ex3_words[0], ex3_words[4]):
    print(ex3_w, "->", [ex3_ids[t] for t in ex3_w])
