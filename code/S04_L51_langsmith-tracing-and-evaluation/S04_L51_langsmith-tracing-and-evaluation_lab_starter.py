"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 51: LangSmith: tracing & evaluation | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S04_L51_langsmith-tracing-and-evaluation_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""
import functools


# ======================================================================
# Exercise 1: Log every call
# Finish the logged decorator. It should call the function, append the
# function's name, its arguments and its output to CALLS, and return the
# output. Then call square on 3 and on 4 and print the log.
# Expected output:
#   square (3,) -> 9
#   square (4,) -> 16
# ======================================================================
print("--- Exercise 1 ---")
CALLS = []

def logged(fn):
    @functools.wraps(fn)
    def wrapper(*args):
        ex1_out = fn(*args)
        # TODO: append {"name": fn.__name__, "args": args, "output": ex1_out} to CALLS
        return ex1_out
    return wrapper

@logged
def square(n):
    return n * n

square(3)
square(4)
for ex1_call in CALLS:
    print(ex1_call["name"], ex1_call["args"], "->", ex1_call["output"])


# ======================================================================
# Exercise 2: A nested trace tree
# Finish the traced decorator so it records each run's depth: add one to
# the depth before calling the function and take one away after. Then
# print the trace tree for answer, indented two spaces per level.
# Expected output:
#   answer -> summary of 2 docs
#     search -> ['a: cats', 'b: cats']
#     summarize -> summary of 2 docs
# ======================================================================
print("--- Exercise 2 ---")
TREE = []
ex2_depth = [0]

def traced(fn):
    @functools.wraps(fn)
    def wrapper(*args):
        ex2_run = {"name": fn.__name__, "depth": ex2_depth[0]}
        TREE.append(ex2_run)
        # TODO: add 1 to ex2_depth[0] before the call
        ex2_run["output"] = fn(*args)
        # TODO: take 1 away from ex2_depth[0] after the call
        return ex2_run["output"]
    return wrapper

@traced
def search(q): return ["a: " + q, "b: " + q]
@traced
def summarize(docs): return "summary of " + str(len(docs)) + " docs"
@traced
def answer(q): return summarize(search(q))

answer("cats")
for ex2_run in TREE:
    print("  " * ex2_run["depth"] + ex2_run["name"], "->", ex2_run["output"])


# ======================================================================
# Exercise 3: Run an experiment
# Write the evaluator: strip spaces from the output, make it lower case,
# and compare it with the reference. Then print PASS or FAIL for each
# test case and the final score as a fraction.
# Expected output:
#   PASS 5+5
#   PASS color of the sky
#   FAIL capital of Japan
#   PASS 10/2
#   score: 3 / 4 = 0.75
# ======================================================================
print("--- Exercise 3 ---")
ex3_dataset = [("5+5", "10"), ("color of the sky", "blue"),
               ("capital of Japan", "tokyo"), ("10/2", "5")]
def ex3_target(q):
    return {"5+5": "10", "color of the sky": " Blue ",
            "capital of Japan": "Kyoto", "10/2": "5"}[q]

def ex3_correct(output, reference):
    # TODO: return True if the cleaned output equals the reference
    return False

ex3_scores = []
for ex3_q, ex3_ref in ex3_dataset:
    ex3_ok = ex3_correct(ex3_target(ex3_q), ex3_ref)
    ex3_scores.append(ex3_ok)
    print("PASS" if ex3_ok else "FAIL", ex3_q)
print("score:", sum(ex3_scores), "/", len(ex3_scores), "=", sum(ex3_scores) / len(ex3_scores))
