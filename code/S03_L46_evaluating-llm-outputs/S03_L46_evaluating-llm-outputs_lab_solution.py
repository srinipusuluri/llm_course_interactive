"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 46: Evaluating LLM outputs | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S03_L46_evaluating-llm-outputs_lab_solution.py
Needs: Python 3.10+ (standard library only)
"""
import re


# ======================================================================
# Exercise 1: Exact match versus keyword
# The expected answers are blue, 7 and h2o, and the model said Blue, The
# answer is 7, and h2o. Count how many pass an exact match after
# lowercasing and stripping spaces, and how many pass a keyword check.
# Expected output:
#   exact match: 2/3
#   keyword: 3/3
# ======================================================================
print("--- Exercise 1 ---")
ex1_expect = ["blue", "7", "h2o"]
ex1_answers = ["Blue", "The answer is 7.", "h2o"]
ex1_exact = sum(a.strip().lower() == e for a, e in zip(ex1_answers, ex1_expect))
ex1_kw = sum(e in a.lower() for a, e in zip(ex1_answers, ex1_expect))
print("exact match:", f"{ex1_exact}/3")
print("keyword:", f"{ex1_kw}/3")


# ======================================================================
# Exercise 2: Match whole words only
# Write a function has_word that checks the expected text appears as a
# whole word, using a regular expression with word boundaries. Compare
# it with the plain keyword check on four answers, including It is 14
# and Parisian food.
# Expected output:
#   It is 4. | keyword: True | word: True
#   It is 14. | keyword: True | word: False
#   Paris! | keyword: True | word: True
#   Parisian food | keyword: True | word: False
# ======================================================================
print("--- Exercise 2 ---")
def has_word(answer, expect):
    pattern = r"\b" + re.escape(expect) + r"\b"
    return re.search(pattern, answer.lower()) is not None

ex2_cases = [("It is 4.", "4"), ("It is 14.", "4"),
             ("Paris!", "paris"), ("Parisian food", "paris")]
for ex2_a, ex2_e in ex2_cases:
    print(ex2_a, "| keyword:", ex2_e in ex2_a.lower(), "| word:", has_word(ex2_a, ex2_e))


# ======================================================================
# Exercise 3: Compare two prompts
# Two prompt versions answered the same four questions. Score both with
# has_word and print each score. Then print which tests one version
# passes and the other fails. Same score, different tests: always look
# closer.
# Expected output:
#   prompt v1: 3/4
#   prompt v2: 3/4
#   regression on test 1
#   fixed test 2
# ======================================================================
print("--- Exercise 3 ---")
def score(answers, expects):
    return [has_word(a, e) for a, e in zip(answers, expects)]

ex3_expects = ["paris", "4", "jupiter", "oxygen"]
ex3_v1 = ["Paris", "4", "Saturn", "Oxygen"]
ex3_v2 = ["The capital is Paris.", "Four", "Jupiter", "Oxygen (O)"]
ex3_s1, ex3_s2 = score(ex3_v1, ex3_expects), score(ex3_v2, ex3_expects)
print("prompt v1:", f"{sum(ex3_s1)}/{len(ex3_s1)}")
print("prompt v2:", f"{sum(ex3_s2)}/{len(ex3_s2)}")
for ex3_i, (ex3_a, ex3_b) in enumerate(zip(ex3_s1, ex3_s2)):
    if ex3_a and not ex3_b:
        print("regression on test", ex3_i)
    if ex3_b and not ex3_a:
        print("fixed test", ex3_i)
