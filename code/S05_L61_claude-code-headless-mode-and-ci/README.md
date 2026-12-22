# Lab for Lecture 61: Claude Code headless mode & CI

Section 5: Claude Code  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S05_L61_claude-code-headless-mode-and-ci_lab_starter.py` (fill in the TODOs) and `S05_L61_claude-code-headless-mode-and-ci_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import json
import shlex
```

## Exercise 1: Build the arguments

Finish build_args so it returns the argument list for a headless run: claude, dash p and the prompt, JSON output, the allowed tools joined with commas, and max turns. Print it as a safely quoted command with shlex.join.

**Starter code**

```python
def build_args(prompt, tools, max_turns):
    # TODO: return ["claude", "-p", prompt, "--output-format", "json",
    #               "--allowedTools", ",".join(tools), "--max-turns", str(max_turns)]
    return ["claude"]

ex1_args = build_args("Fix test_login (keep the API)", ["Read", "Edit", "Bash(pytest:*)"], 4)
print(len(ex1_args), "arguments")
print(shlex.join(ex1_args))
```

**Expected output**

```text
9 arguments
claude -p 'Fix test_login (keep the API)' --output-format json --allowedTools 'Read,Edit,Bash(pytest:*)' --max-turns 4
```

## Exercise 2: A stricter CI gate

Finish ci_check. Fail with exit 1 if the agent errored, if the cost is over the budget of 0.05, or if it used more than 5 turns. Otherwise return 0 and ok. Check four JSON results.

**Starter code**

```python
def ci_check(res, budget=0.05, max_turns=5):
    # TODO: return 1, "agent errored"  if res["is_error"]
    # TODO: return 1, "over budget"    if res["total_cost_usd"] > budget
    # TODO: return 1, "too many turns" if res["num_turns"] > max_turns
    return 0, "ok"

EX2_RUNS = [
    '{"is_error": false, "total_cost_usd": 0.012, "num_turns": 2}',
    '{"is_error": false, "total_cost_usd": 0.081, "num_turns": 4}',
    '{"is_error": true, "total_cost_usd": 0.003, "num_turns": 1}',
    '{"is_error": false, "total_cost_usd": 0.02, "num_turns": 9}',
]
for ex2_i, ex2_line in enumerate(EX2_RUNS, 1):
    ex2_code, ex2_why = ci_check(json.loads(ex2_line))
    print(f"run {ex2_i}: exit {ex2_code} {ex2_why}")
```

**Expected output**

```text
run 1: exit 0 ok
run 2: exit 1 over budget
run 3: exit 1 agent errored
run 4: exit 1 too many turns
```

## Exercise 3: Gate a whole pipeline

Write pipeline. Check every job with ci_check and print its line, then add up the costs. The pipeline fails if any job fails, or if the total cost is over 0.06. Here every job passes, but the total does not.

**Starter code**

```python
EX3_JOBS = [
    ("review", '{"is_error": false, "result": "2 bugs found", "total_cost_usd": 0.024, "num_turns": 3}'),
    ("tests", '{"is_error": false, "result": "all tests pass", "total_cost_usd": 0.018, "num_turns": 2}'),
    ("docs", '{"is_error": false, "result": "README updated", "total_cost_usd": 0.027, "num_turns": 4}'),
]

def pipeline(jobs, total_budget=0.06):
    total, failed = 0.0, 0
    for name, line in jobs:
        res = json.loads(line)
        # TODO: code, why = ci_check(res); count failures; add the job's cost to total
        # TODO: print(f"{name}: exit {code} {why} | {res['result']}")
    print("total cost:", round(total, 3))
    # TODO: return 1, "a job failed" if any failed, 1, "over total budget" if
    #       total > total_budget, otherwise 0, "ok"
    return 0, "not checked"

ex3_code, ex3_why = pipeline(EX3_JOBS)
print("pipeline exit:", ex3_code, ex3_why)
```

**Expected output**

```text
review: exit 0 ok | 2 bugs found
tests: exit 0 ok | all tests pass
docs: exit 0 ok | README updated
total cost: 0.069
pipeline exit: 1 over total budget
```

---

## Solutions

### Exercise 1: Build the arguments

```python
def build_args(prompt, tools, max_turns):
    return ["claude", "-p", prompt, "--output-format", "json",
            "--allowedTools", ",".join(tools), "--max-turns", str(max_turns)]

ex1_args = build_args("Fix test_login (keep the API)", ["Read", "Edit", "Bash(pytest:*)"], 4)
print(len(ex1_args), "arguments")
print(shlex.join(ex1_args))
```

### Exercise 2: A stricter CI gate

```python
def ci_check(res, budget=0.05, max_turns=5):
    if res["is_error"]:
        return 1, "agent errored"
    if res["total_cost_usd"] > budget:
        return 1, "over budget"
    if res["num_turns"] > max_turns:
        return 1, "too many turns"
    return 0, "ok"

EX2_RUNS = [
    '{"is_error": false, "total_cost_usd": 0.012, "num_turns": 2}',
    '{"is_error": false, "total_cost_usd": 0.081, "num_turns": 4}',
    '{"is_error": true, "total_cost_usd": 0.003, "num_turns": 1}',
    '{"is_error": false, "total_cost_usd": 0.02, "num_turns": 9}',
]
for ex2_i, ex2_line in enumerate(EX2_RUNS, 1):
    ex2_code, ex2_why = ci_check(json.loads(ex2_line))
    print(f"run {ex2_i}: exit {ex2_code} {ex2_why}")
```

### Exercise 3: Gate a whole pipeline

```python
EX3_JOBS = [
    ("review", '{"is_error": false, "result": "2 bugs found", "total_cost_usd": 0.024, "num_turns": 3}'),
    ("tests", '{"is_error": false, "result": "all tests pass", "total_cost_usd": 0.018, "num_turns": 2}'),
    ("docs", '{"is_error": false, "result": "README updated", "total_cost_usd": 0.027, "num_turns": 4}'),
]

def pipeline(jobs, total_budget=0.06):
    total, failed = 0.0, 0
    for name, line in jobs:
        res = json.loads(line)
        code, why = ci_check(res)
        failed += code
        total += res["total_cost_usd"]
        print(f"{name}: exit {code} {why} | {res['result']}")
    print("total cost:", round(total, 3))
    if failed:
        return 1, "a job failed"
    if total > total_budget:
        return 1, "over total budget"
    return 0, "ok"

ex3_code, ex3_why = pipeline(EX3_JOBS)
print("pipeline exit:", ex3_code, ex3_why)
```
