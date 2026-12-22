"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 52: Claude Code: the agent loop (read, edit, run) | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S05_L52_claude-code-the-agent-loop-read-edit-run_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""

# ======================================================================
# Exercise 1: An Edit tool
# Write edit_file. If the old text is in the file, replace it with the
# new text and return edited and the path. If not, return no match in
# and the path, and leave the file alone.
# Expected output:
#   edited hello.py
#   no match in hello.py
#   print('Hello')
# ======================================================================
print("--- Exercise 1 ---")
def edit_file(files, path, old, new):
    # TODO: if old is in files[path], replace it and return "edited " + path
    # TODO: otherwise return "no match in " + path
    return ""

ex1_files = {"hello.py": "print('Helo')"}
print(edit_file(ex1_files, "hello.py", "Helo", "Hello"))
print(edit_file(ex1_files, "hello.py", "Bye", "Hi"))
print(ex1_files["hello.py"])


# ======================================================================
# Exercise 2: A test runner
# Write run_checks. It runs mul.py, checks mul of 3 and 4 is 12 and mul
# of 0 and 5 is 0, and returns PASS, or FAIL with the first wrong case.
# Run it, fix the bug with edit_file, then run it again.
# Expected output:
#   FAIL: mul(3, 4) = 7, expected 12
#   edited mul.py
#   PASS
# ======================================================================
print("--- Exercise 2 ---")
def run_checks(files):
    ex2_ns = {}
    exec(files["mul.py"], ex2_ns)
    # TODO: for a, b, want in [(3, 4, 12), (0, 5, 0)]: compare ex2_ns["mul"](a, b)
    #       return f"FAIL: mul({a}, {b}) = {got}, expected {want}" on a mismatch
    return "not checked yet"

ex2_files = {"mul.py": "def mul(a, b): return a + b"}
print(run_checks(ex2_files))
print(edit_file(ex2_files, "mul.py", "a + b", "a * b"))
print(run_checks(ex2_files))


# ======================================================================
# Exercise 3: The agent loop
# The scripted agent picks Bash, Read or Edit from the last result.
# Finish the loop: run the chosen tool, print the step and the result,
# and add the result to the history. When the agent says done, print the
# tool count.
# Expected output:
#   step 1: Bash -> FAIL: mul(3, 4) = 7, expected 12
#   step 2: Read -> def mul(a, b): return a + b
#   step 3: Edit -> edited mul.py
#   step 4: Bash -> PASS
#   done after 4 tool calls
# ======================================================================
print("--- Exercise 3 ---")
ex3_files = {"mul.py": "def mul(a, b): return a + b"}
ex3_tools = {"Read": lambda p: ex3_files[p],
             "Edit": lambda p, old, new: edit_file(ex3_files, p, old, new),
             "Bash": lambda cmd: run_checks(ex3_files)}

def ex3_agent(history):
    last = history[-1]
    if len(history) == 1:          return ("Bash", ("run checks",))
    if last.startswith("FAIL"):    return ("Read", ("mul.py",))
    if "a + b" in last:            return ("Edit", ("mul.py", "a + b", "a * b"))
    if last.startswith("edited"):  return ("Bash", ("run checks",))
    return ("DONE", ())

ex3_history = ["Make the mul checks pass"]
for ex3_step in range(1, 8):
    ex3_action, ex3_args = ex3_agent(ex3_history)
    if ex3_action == "DONE":
        print("done after", ex3_step - 1, "tool calls")
        break
    # TODO: ex3_obs = ex3_tools[ex3_action](*ex3_args)
    # TODO: print(f"step {ex3_step}: {ex3_action} -> {ex3_obs}")
    # TODO: add ex3_obs to ex3_history
