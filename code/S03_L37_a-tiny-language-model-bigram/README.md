# Lab for Lecture 37: A tiny language model (bigram)

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L37_a-tiny-language-model-bigram_lab_starter.py` (fill in the TODOs) and `S03_L37_a-tiny-language-model-bigram_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
from collections import defaultdict, Counter
```

## Exercise 1: Count the bigrams

Use the text: i like tea, full stop, i like cake, full stop, you like tea, full stop. Count which word follows which, then print the sorted counts after like and after the full stop.

**Starter code**

```python
ex1_words = "i like tea . i like cake . you like tea .".split()
ex1_counts = defaultdict(Counter)
# TODO: for each adjacent pair (zip), add 1 to ex1_counts[first][second]
print("after 'like':", sorted(ex1_counts["like"].items()))
print("after '.':", sorted(ex1_counts["."].items()))
```

**Expected output**

```text
after 'like': [('cake', 1), ('tea', 2)]
after '.': [('i', 1), ('you', 1)]
```

## Exercise 2: Counts to probabilities

Write next_probs, taking the counts and a word, which divides each count by the total for that word and returns the chances rounded to 3 places, in sorted order. Print the chances after like and after i.

**Starter code**

```python
def next_probs(counts, word):
    # TODO: total = sum of counts[word]; return {w: round(c / total, 3) ...} sorted by w
    return {}

print("P(next | like):", next_probs(ex1_counts, "like"))
print("P(next | i):", next_probs(ex1_counts, "i"))
```

**Expected output**

```text
P(next | like): {'cake': 0.333, 'tea': 0.667}
P(next | i): {'like': 1.0}
```

## Exercise 3: Greedy generation

Build bigram counts for the new text in the file. Starting from the, always pick the most common next word, with ties going to the word seen first. Generate 6 more words and print the sentence. Why does it repeat?

**Starter code**

```python
ex3_words = "the sun is hot . the sun is bright . the moon is cold .".split()
ex3_counts = defaultdict(Counter)
# TODO: count the bigrams of ex3_words into ex3_counts
ex3_word, ex3_out = "the", ["the"]
# TODO: 6 times: ex3_word = ex3_counts[ex3_word].most_common(1)[0][0]; append it
# print(" ".join(ex3_out))
```

**Expected output**

```text
the sun is hot . the sun
```

---

## Solutions

### Exercise 1: Count the bigrams

```python
ex1_words = "i like tea . i like cake . you like tea .".split()
ex1_counts = defaultdict(Counter)
for ex1_a, ex1_b in zip(ex1_words, ex1_words[1:]):
    ex1_counts[ex1_a][ex1_b] += 1
print("after 'like':", sorted(ex1_counts["like"].items()))
print("after '.':", sorted(ex1_counts["."].items()))
```

### Exercise 2: Counts to probabilities

```python
def next_probs(counts, word):
    total = sum(counts[word].values())
    return {w: round(c / total, 3) for w, c in sorted(counts[word].items())}

print("P(next | like):", next_probs(ex1_counts, "like"))
print("P(next | i):", next_probs(ex1_counts, "i"))
```

### Exercise 3: Greedy generation

```python
ex3_words = "the sun is hot . the sun is bright . the moon is cold .".split()
ex3_counts = defaultdict(Counter)
for ex3_a, ex3_b in zip(ex3_words, ex3_words[1:]):
    ex3_counts[ex3_a][ex3_b] += 1
ex3_word, ex3_out = "the", ["the"]
for _ in range(6):
    ex3_word = ex3_counts[ex3_word].most_common(1)[0][0]
    ex3_out.append(ex3_word)
print(" ".join(ex3_out))
```
