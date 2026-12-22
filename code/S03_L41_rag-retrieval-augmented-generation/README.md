# Lab for Lecture 41: RAG: retrieval-augmented generation

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L41_rag-retrieval-augmented-generation_lab_starter.py` (fill in the TODOs) and `S03_L41_rag-retrieval-augmented-generation_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+, numpy and scikit-learn (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
```

## Exercise 1: Retrieve the best match

Three short notes describe a list, a dictionary and a tuple. For the question which type maps a key to a value, fit TF-IDF, compute the cosine similarities, and print them rounded to 2 places with the retrieved note.

**Starter code**

```python
ex1_docs = ["Python lists keep items in order and can be changed.",
            "A dictionary maps each key to a value for fast lookup.",
            "A tuple is like a list but cannot be changed."]
ex1_q = "Which type maps a key to a value?"
# TODO: ex1_vec = TfidfVectorizer().fit(ex1_docs + [ex1_q])
# TODO: ex1_s = cosine similarity of the question with each doc
# TODO: print the similarities (.round(2)) and the doc at ex1_s.argmax()
```

**Expected output**

```text
similarities: [0.   0.43 0.  ]
retrieved: A dictionary maps each key to a value for fast lookup.
```

## Exercise 2: Top-2 context in the prompt

Four office notes are given. For the question what time do the office doors open, rank the notes by cosine similarity, keep the best 2, and build a prompt that holds both, one per line, before the question. Print it.

**Starter code**

```python
ex2_docs = ["The office doors open at 9 am on weekdays.",
            "Parking is free in the north garage.",
            "The office closes at 6 pm on weekdays.",
            "Lunch is served in the cafeteria at noon."]
ex2_q = "What time do the office doors open?"
ex2_vec = TfidfVectorizer().fit(ex2_docs + [ex2_q])
ex2_s = cosine_similarity(ex2_vec.transform([ex2_q]), ex2_vec.transform(ex2_docs))[0]
# TODO: ex2_top = the 2 best indices, best first (np.argsort(ex2_s)[::-1][:2])
# TODO: join those docs with newlines into ex2_context
# TODO: print(f"Answer using only this context:\n{ex2_context}\n\nQuestion: {ex2_q}")
```

**Expected output**

```text
Answer using only this context:
The office doors open at 9 am on weekdays.
The office closes at 6 pm on weekdays.

Question: What time do the office doors open?
```

## Exercise 3: Fix the lesson's miss

Write a tokenizer simple_words that lowercases, splits into words and strips a final s from words longer than 3 letters. Use it with a short stop word list on the lesson's documents and question. Print the scores and the retrieved document.

**Starter code**

```python
def simple_words(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    # TODO: drop a final 's' from words longer than 3 letters
    return words

ex3_docs = ["Our refund policy allows returns within 30 days of purchase.",
            "Shipping takes 3 to 5 business days within the country.",
            "Premium support is available 24/7 for enterprise customers."]
ex3_q = "How long do I have to return an item?"
ex3_stop = ["how", "do", "i", "have", "to", "an", "our", "of", "is", "for", "the", "a"]
ex3_vec = TfidfVectorizer(tokenizer=simple_words, token_pattern=None,
                          stop_words=ex3_stop).fit(ex3_docs + [ex3_q])
ex3_s = cosine_similarity(ex3_vec.transform([ex3_q]), ex3_vec.transform(ex3_docs))[0]
print("similarities:", ex3_s.round(2))
print("retrieved:", ex3_docs[ex3_s.argmax()])
```

**Expected output**

```text
similarities: [0.15 0.   0.  ]
retrieved: Our refund policy allows returns within 30 days of purchase.
```

---

## Solutions

### Exercise 1: Retrieve the best match

```python
ex1_docs = ["Python lists keep items in order and can be changed.",
            "A dictionary maps each key to a value for fast lookup.",
            "A tuple is like a list but cannot be changed."]
ex1_q = "Which type maps a key to a value?"
ex1_vec = TfidfVectorizer().fit(ex1_docs + [ex1_q])
ex1_s = cosine_similarity(ex1_vec.transform([ex1_q]), ex1_vec.transform(ex1_docs))[0]
print("similarities:", ex1_s.round(2))
print("retrieved:", ex1_docs[ex1_s.argmax()])
```

### Exercise 2: Top-2 context in the prompt

```python
ex2_docs = ["The office doors open at 9 am on weekdays.",
            "Parking is free in the north garage.",
            "The office closes at 6 pm on weekdays.",
            "Lunch is served in the cafeteria at noon."]
ex2_q = "What time do the office doors open?"
ex2_vec = TfidfVectorizer().fit(ex2_docs + [ex2_q])
ex2_s = cosine_similarity(ex2_vec.transform([ex2_q]), ex2_vec.transform(ex2_docs))[0]
ex2_top = np.argsort(ex2_s)[::-1][:2]
ex2_context = "\n".join(ex2_docs[i] for i in ex2_top)
print(f"Answer using only this context:\n{ex2_context}\n\nQuestion: {ex2_q}")
```

### Exercise 3: Fix the lesson's miss

```python
def simple_words(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words]

ex3_docs = ["Our refund policy allows returns within 30 days of purchase.",
            "Shipping takes 3 to 5 business days within the country.",
            "Premium support is available 24/7 for enterprise customers."]
ex3_q = "How long do I have to return an item?"
ex3_stop = ["how", "do", "i", "have", "to", "an", "our", "of", "is", "for", "the", "a"]
ex3_vec = TfidfVectorizer(tokenizer=simple_words, token_pattern=None,
                          stop_words=ex3_stop).fit(ex3_docs + [ex3_q])
ex3_s = cosine_similarity(ex3_vec.transform([ex3_q]), ex3_vec.transform(ex3_docs))[0]
print("similarities:", ex3_s.round(2))
print("retrieved:", ex3_docs[ex3_s.argmax()])
```
