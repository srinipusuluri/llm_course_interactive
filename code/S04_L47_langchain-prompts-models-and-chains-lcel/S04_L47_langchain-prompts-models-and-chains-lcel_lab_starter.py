"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 47: LangChain: prompts, models & chains (LCEL) | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S04_L47_langchain-prompts-models-and-chains-lcel_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""

# ======================================================================
# Exercise 1: invoke and batch
# Finish the batch method of the Step class so it calls invoke on every
# input and returns a list. Then print double dot invoke of 5 and double
# dot batch of 1, 2 and 3.
# Expected output:
#   10
#   [2, 4, 6]
# ======================================================================
print("--- Exercise 1 ---")
class Step:
    def __init__(self, fn, name):
        self.fn, self.name = fn, name
    def invoke(self, x):
        return self.fn(x)
    def batch(self, xs):
        # TODO: return a list with invoke(x) for every x in xs
        return []

ex1_double = Step(lambda n: n * 2, "double")
print(ex1_double.invoke(5))
print(ex1_double.batch([1, 2, 3]))


# ======================================================================
# Exercise 2: The pipe operator
# Make a PipeStep class that adds the pipe operator to Step. It returns
# a new PipeStep that runs the left step, then the right one, with both
# names joined. Chain add one and double, then invoke it on 5.
# Expected output:
#   chain: add_one | double
#   result: 12
# ======================================================================
print("--- Exercise 2 ---")
class PipeStep(Step):
    def __or__(self, other):
        # TODO: return a PipeStep whose fn runs self, then other,
        #       named self.name + " | " + other.name
        return self

ex2_add_one = PipeStep(lambda n: n + 1, "add_one")
ex2_double = PipeStep(lambda n: n * 2, "double")
ex2_chain = ex2_add_one | ex2_double
print("chain:", ex2_chain.name)
print("result:", ex2_chain.invoke(5))


# ======================================================================
# Exercise 3: A prompt chain
# Use PipeStep to chain a prompt template, a fake model and a parser
# that removes the model tag and turns the text to upper case. Print the
# chain's name, then run batch on the two inputs and print each answer.
# Expected output:
#   prompt | model | parser
#   TRANSLATE CAT TO FRENCH.
#   TRANSLATE DOG TO SPANISH.
# ======================================================================
print("--- Exercise 3 ---")
ex3_prompt = PipeStep(lambda d: f"Translate {d['word']} to {d['lang']}.", "prompt")
ex3_model = PipeStep(lambda p: "AI says: " + p, "model")
# TODO: ex3_parser removes "AI says: " and calls .upper()
# TODO: ex3_chain = ex3_prompt | ex3_model | ex3_parser
ex3_inputs = [{"word": "cat", "lang": "French"}, {"word": "dog", "lang": "Spanish"}]
# print(ex3_chain.name)
# for ex3_answer in ex3_chain.batch(ex3_inputs):
#     print(ex3_answer)
