"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 48: LangChain: tools & agents | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S04_L48_langchain-tools-and-agents_lab_solution.py
Needs: Python 3.10+ (standard library only)
"""
import inspect
import json


# ======================================================================
# Exercise 1: Describe a tool
# Write describe, which returns a dictionary with the function's name,
# its docstring as the description, and each argument's type name. Print
# it as JSON for the multiply function.
# Expected output:
#   {"name": "multiply", "description": "Multiply two integers.", "args": {"a": "int", "b": "int"}}
# ======================================================================
print("--- Exercise 1 ---")
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

def describe(fn):
    ex1_params = inspect.signature(fn).parameters
    ex1_args = {n: p.annotation.__name__ for n, p in ex1_params.items()}
    return {"name": fn.__name__, "description": (fn.__doc__ or "").strip(),
            "args": ex1_args}

print(json.dumps(describe(multiply)))


# ======================================================================
# Exercise 2: Run a tool by name
# Write run_tool, which takes a tool call with a name and arguments,
# finds the tool in TOOLBOX and runs it. For an unknown name it returns
# an error message. Try add with 2 and 40, then a tool called divide.
# Expected output:
#   42
#   error: unknown tool divide
# ======================================================================
print("--- Exercise 2 ---")
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

TOOLBOX = {"add": add, "multiply": multiply}

def run_tool(call):
    if call["name"] not in TOOLBOX:
        return "error: unknown tool " + call["name"]
    return TOOLBOX[call["name"]](**call["args"])

print(run_tool({"name": "add", "args": {"a": 2, "b": 40}}))
print(run_tool({"name": "divide", "args": {"a": 1, "b": 2}}))


# ======================================================================
# Exercise 3: A two-tool agent loop
# The scripted model asks for multiply with 6 and 7, then add with that
# result and 8, then answers. Finish the loop: run each tool call with
# run_tool, print it, and append the result as a tool message.
# Expected output:
#   ran multiply {'a': 6, 'b': 7} -> 42
#   ran add {'a': 42, 'b': 8} -> 50
#   Final answer: 50
# ======================================================================
print("--- Exercise 3 ---")
def ex3_model(msgs):
    ex3_results = [m["content"] for m in msgs if m["role"] == "tool"]
    if len(ex3_results) == 0:
        return {"tool_call": {"name": "multiply", "args": {"a": 6, "b": 7}}}
    if len(ex3_results) == 1:
        return {"tool_call": {"name": "add", "args": {"a": ex3_results[0], "b": 8}}}
    return {"text": "Final answer: " + str(ex3_results[-1])}

ex3_messages = [{"role": "user", "content": "What is 6 times 7, plus 8?"}]
for ex3_step in range(5):
    ex3_reply = ex3_model(ex3_messages)
    if "text" in ex3_reply:
        print(ex3_reply["text"])
        break
    ex3_call = ex3_reply["tool_call"]
    ex3_result = run_tool(ex3_call)
    print("ran", ex3_call["name"], ex3_call["args"], "->", ex3_result)
    ex3_messages.append({"role": "tool", "content": ex3_result})
