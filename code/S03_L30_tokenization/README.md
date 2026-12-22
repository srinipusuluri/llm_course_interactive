# Lab for Lecture 30: Tokenization

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L30_tokenization_lab_starter.py` (fill in the TODOs) and `S03_L30_tokenization_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
from collections import Counter
```

## Exercise 1: Count the pairs

Split the words hug, pug, hug and bug into characters. Count every adjacent pair with a Counter, then print how many different pairs there are and the most common pair with its count.

**Starter code**

```python
ex1_words = [list(w) for w in "hug pug hug bug".split()]
ex1_pairs = Counter()
# TODO: loop over the words and add 1 for every adjacent pair (use zip)
# TODO: ex1_best, ex1_n = ex1_pairs.most_common(1)[0]
# print("distinct pairs:", len(ex1_pairs))
# print("most common:", ex1_best, "seen", ex1_n, "times")
```

**Expected output**

```text
distinct pairs: 4
most common: ('u', 'g') seen 4 times
```

## Exercise 2: Merge one word

Write merge_word, which takes one word as a list of symbols and a pair, and glues every occurrence of that pair into one symbol. Test it on hugs with the pair u and g, and on the symbols a, b, a, b with the pair a and b.

**Starter code**

```python
def merge_word(symbols, pair):
    # TODO: walk with an index i; if symbols i and i+1 equal the pair,
    # append them joined and jump by 2, otherwise append one and step by 1
    return symbols

print(merge_word(list("hugs"), ("u", "g")))
print(merge_word(list("abab"), ("a", "b")))
```

**Expected output**

```text
['h', 'ug', 's']
['ab', 'ab']
```

## Exercise 3: Tokens to IDs

Run 3 BPE merges on the text hug hug hug pug pugs bug, with an end marker on every word. Then give each final token an ID in sorted order, and print the tokens and IDs for hug and for pugs.

**Starter code**

```python
ex3_words = [list(w) + ["_"] for w in "hug hug hug pug pugs bug".split()]
for ex3_step in range(1, 4):
    # TODO: count the pairs, take the most common one, merge it in every word
    # with merge_word, then print f"merge {ex3_step}: {ex3_pair}"
    pass
# TODO: ex3_vocab = sorted set of all tokens; ex3_ids maps token -> index
# TODO: print the tokens and IDs of ex3_words[0] (hug) and ex3_words[4] (pugs)
```

**Expected output**

```text
merge 1: ('u', 'g')
merge 2: ('ug', '_')
merge 3: ('h', 'ug_')
['hug_'] -> [2]
['p', 'ug', 's', '_'] -> [3, 5, 4, 0]
```

---

## Solutions

### Exercise 1: Count the pairs

```python
ex1_words = [list(w) for w in "hug pug hug bug".split()]
ex1_pairs = Counter()
for ex1_w in ex1_words:
    for ex1_a, ex1_b in zip(ex1_w, ex1_w[1:]):
        ex1_pairs[(ex1_a, ex1_b)] += 1
ex1_best, ex1_n = ex1_pairs.most_common(1)[0]
print("distinct pairs:", len(ex1_pairs))
print("most common:", ex1_best, "seen", ex1_n, "times")
```

### Exercise 2: Merge one word

```python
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
```

### Exercise 3: Tokens to IDs

```python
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
```
