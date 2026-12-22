# Lab for Lecture 56: Claude Code slash commands & subagents

Section 5: Claude Code  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S05_L56_claude-code-slash-commands-and-subagents_lab_starter.py` (fill in the TODOs) and `S05_L56_claude-code-slash-commands-and-subagents_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

## Exercise 1: Expand a command

Finish expand so it takes a typed line like slash explain recursion, finds the template for the command name and replaces $ARGUMENTS with the argument. Expand two typed commands.

**Starter code**

```python
EX1_COMMANDS = {
    "explain": "Explain $ARGUMENTS in simple words, with one example.",
    "fix-issue": "Fix GitHub issue $ARGUMENTS. Write a failing test, then fix it.",
}

def expand(typed):
    name, _, arg = typed[1:].partition(" ")
    # TODO: return EX1_COMMANDS[name] with "$ARGUMENTS" replaced by arg
    return None

print(expand("/explain recursion"))
print(expand("/fix-issue 42"))
```

**Expected output**

```text
Explain recursion in simple words, with one example.
Fix GitHub issue 42. Write a failing test, then fix it.
```

## Exercise 2: Read a subagent file

Finish parse_agent. Split the text on the three dashes into frontmatter and body, turn each key colon value line into a dictionary entry, and return the settings and the stripped body.

**Starter code**

```python
EX2_AGENT = """---
name: test-runner
description: Runs the test suite and reports failures.
tools: Bash, Read
---
Run the tests. Report only the failing ones, with the error line.
"""

def parse_agent(md):
    # TODO: _, front, body = md.split("---", 2)
    # TODO: for each line in front, split at the first ":" into key and value
    return {}, ""

ex2_meta, ex2_body = parse_agent(EX2_AGENT)
print("name  :", ex2_meta.get("name"))
print("tools :", ex2_meta.get("tools", "").split(", "))
print("prompt:", ex2_body)
```

**Expected output**

```text
name  : test-runner
tools : ['Bash', 'Read']
prompt: Run the tests. Report only the failing ones, with the error line.
```

## Exercise 3: Only a summary comes back

Finish allowed and run_subagent. The subagent keeps every step in its own private context, allows only the tools in its list, and returns just one summary line. The main conversation grows by one message.

**Starter code**

```python
def allowed(meta, tool):
    # TODO: return True if tool is in meta["tools"].split(", ")
    return False

def run_subagent(meta, requests):
    context = []                       # the subagent's own context window
    for tool in requests:
        context.append((tool, allowed(meta, tool)))
    # TODO: count the allowed and denied steps and return
    #   f"{meta['name']}: {n_ok} allowed, {n_no} denied ({len(context)} steps kept private)"
    return None

ex3_main = ["user: run the tests and tell me what failed"]
ex3_main.append(run_subagent(ex2_meta, ["Read", "Edit", "Bash", "Write"]))
print(ex3_main[-1])
print("main conversation messages:", len(ex3_main))
```

**Expected output**

```text
test-runner: 2 allowed, 2 denied (4 steps kept private)
main conversation messages: 2
```

---

## Solutions

### Exercise 1: Expand a command

```python
EX1_COMMANDS = {
    "explain": "Explain $ARGUMENTS in simple words, with one example.",
    "fix-issue": "Fix GitHub issue $ARGUMENTS. Write a failing test, then fix it.",
}

def expand(typed):
    name, _, arg = typed[1:].partition(" ")
    return EX1_COMMANDS[name].replace("$ARGUMENTS", arg)

print(expand("/explain recursion"))
print(expand("/fix-issue 42"))
```

### Exercise 2: Read a subagent file

```python
EX2_AGENT = """---
name: test-runner
description: Runs the test suite and reports failures.
tools: Bash, Read
---
Run the tests. Report only the failing ones, with the error line.
"""

def parse_agent(md):
    _, front, body = md.split("---", 2)
    meta = {}
    for line in front.strip().splitlines():
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, body.strip()

ex2_meta, ex2_body = parse_agent(EX2_AGENT)
print("name  :", ex2_meta.get("name"))
print("tools :", ex2_meta.get("tools", "").split(", "))
print("prompt:", ex2_body)
```

### Exercise 3: Only a summary comes back

```python
def allowed(meta, tool):
    return tool in meta["tools"].split(", ")

def run_subagent(meta, requests):
    context = []                       # the subagent's own context window
    for tool in requests:
        context.append((tool, allowed(meta, tool)))
    n_ok = sum(1 for _, ok in context if ok)
    n_no = len(context) - n_ok
    return f"{meta['name']}: {n_ok} allowed, {n_no} denied ({len(context)} steps kept private)"

ex3_main = ["user: run the tests and tell me what failed"]
ex3_main.append(run_subagent(ex2_meta, ["Read", "Edit", "Bash", "Write"]))
print(ex3_main[-1])
print("main conversation messages:", len(ex3_main))
```
