# Lab for Lecture 31: Embeddings & cosine similarity

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L31_embeddings-and-cosine-similarity_lab_starter.py` (fill in the TODOs) and `S03_L31_embeddings-and-cosine-similarity_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and numpy (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import numpy as np
```

## Exercise 1: Cosine by hand

Take the vectors 1, 2, 2 and 2, 1, 2. Print their dot product, their two lengths, and their cosine similarity rounded to 3 places.

**Starter code**

```python
ex1_a = np.array([1.0, 2.0, 2.0])
ex1_b = np.array([2.0, 1.0, 2.0])
# TODO: ex1_dot = dot product; ex1_cos = dot / (length of a * length of b)
# print("dot =", float(ex1_dot))
# print("lengths =", float(np.linalg.norm(ex1_a)), float(np.linalg.norm(ex1_b)))
# print("cosine =", round(float(ex1_cos), 3))
```

**Expected output**

```text
dot = 8.0
lengths = 3.0 3.0
cosine = 0.889
```

## Exercise 2: A cosine function

Write a cosine function for two vectors that returns a Python float. Check three cases: the vector 3, 4 against ten times itself, the vectors 1, 0 and 0, 1, and the vector 3, 4 against its negative. Round each to 3 places.

**Starter code**

```python
def cosine(a, b):
    # TODO: return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return 0.0

ex2_v = np.array([3.0, 4.0])
print("same direction:", round(cosine(ex2_v, 10 * ex2_v), 3))
print("at right angles:", round(cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 3))
print("opposite:", round(cosine(ex2_v, -ex2_v), 3))
```

**Expected output**

```text
same direction: 1.0
at right angles: 0.0
opposite: -1.0
```

## Exercise 3: A tiny semantic search

Four items have toy vectors for fruit-ness, sweetness and tech-ness. Rank all four by cosine similarity to the query vector 0.7, 0.9, 0.2, best first, and print each name with its score to 3 places.

**Starter code**

```python
ex3_emb = {
    "apple":  np.array([0.9, 0.8, 0.1]),
    "banana": np.array([0.8, 0.9, 0.0]),
    "laptop": np.array([0.1, 0.0, 0.9]),
    "phone":  np.array([0.2, 0.1, 0.8]),
}
ex3_query = np.array([0.7, 0.9, 0.2])
# TODO: ex3_ranked = names sorted by cosine(ex3_query, vector), highest first
# TODO: for each name print f"{name:7}{score:.3f}"
```

**Expected output**

```text
banana 0.983
apple  0.979
phone  0.406
laptop 0.238
```

---

## Solutions

### Exercise 1: Cosine by hand

```python
ex1_a = np.array([1.0, 2.0, 2.0])
ex1_b = np.array([2.0, 1.0, 2.0])
ex1_dot = ex1_a @ ex1_b
ex1_cos = ex1_dot / (np.linalg.norm(ex1_a) * np.linalg.norm(ex1_b))
print("dot =", float(ex1_dot))
print("lengths =", float(np.linalg.norm(ex1_a)), float(np.linalg.norm(ex1_b)))
print("cosine =", round(float(ex1_cos), 3))
```

### Exercise 2: A cosine function

```python
def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

ex2_v = np.array([3.0, 4.0])
print("same direction:", round(cosine(ex2_v, 10 * ex2_v), 3))
print("at right angles:", round(cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 3))
print("opposite:", round(cosine(ex2_v, -ex2_v), 3))
```

### Exercise 3: A tiny semantic search

```python
ex3_emb = {
    "apple":  np.array([0.9, 0.8, 0.1]),
    "banana": np.array([0.8, 0.9, 0.0]),
    "laptop": np.array([0.1, 0.0, 0.9]),
    "phone":  np.array([0.2, 0.1, 0.8]),
}
ex3_query = np.array([0.7, 0.9, 0.2])
ex3_ranked = sorted(ex3_emb, key=lambda w: cosine(ex3_query, ex3_emb[w]), reverse=True)
for ex3_w in ex3_ranked:
    print(f"{ex3_w:7}{cosine(ex3_query, ex3_emb[ex3_w]):.3f}")
```
