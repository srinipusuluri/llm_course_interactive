# Lab for Lecture 55: Claude Code hooks: guardrails and automation

Section 5: Claude Code  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S05_L55_claude-code-hooks-guardrails-and-automation_lab_starter.py` (fill in the TODOs) and `S05_L55_claude-code-hooks-guardrails-and-automation_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import json
import re
```

## Exercise 1: Block sudo

Finish block_sudo so it returns 2 and the message Blocked: sudo is not allowed when the command contains sudo, and 0 otherwise. Then test both commands.

**Starter code**

```python
def block_sudo(event):
    cmd = event.get("tool_input", {}).get("command", "")
    # TODO: if "sudo" is in cmd, return 2, "Blocked: sudo is not allowed"
    return 0, ""

for ex1_cmd in ("ls -la", "sudo apt install vim"):
    ex1_code, ex1_msg = block_sudo({"tool_input": {"command": ex1_cmd}})
    print(f"{ex1_cmd}: exit {ex1_code} {ex1_msg}".strip())
```

**Expected output**

```text
ls -la: exit 0
sudo apt install vim: exit 2 Blocked: sudo is not allowed
```

## Exercise 2: Which hooks match?

Write a matching function that returns the names of the hooks whose matcher fully matches a tool name, using re.fullmatch. Try Edit, Write and Bash, and notice what the matcher dot star does.

**Starter code**

```python
EX2_HOOKS = [("Edit|Write", "format"), ("Edit", "lint"), (".*", "log")]

def matching(tool):
    # TODO: return [name for matcher, name in EX2_HOOKS if re.fullmatch(matcher, tool)]
    return []

for ex2_tool in ("Edit", "Write", "Bash"):
    print(ex2_tool, "->", matching(ex2_tool))
```

**Expected output**

```text
Edit -> ['format', 'lint', 'log']
Write -> ['format', 'log']
Bash -> ['log']
```

## Exercise 3: Guard secrets, log the rest

Finish protect_env and run_tool. Run the PreToolUse hooks whose matcher fully matches the tool, stop with BLOCKED if one returns 2, then run the PostToolUse hooks and return DONE. A blocked call never reaches the logger.

**Starter code**

```python
ex3_log = []

def protect_env(event):
    path = event["tool_input"].get("file_path", "")
    # TODO: if path ends with ".env", return 2, ".env holds secrets"
    return 0, ""

def log_tool(event):
    ex3_log.append(event["tool_name"])
    return 0, ""

EX3_HOOKS = {"PreToolUse": [("Read|Edit", protect_env)],
             "PostToolUse": [(".*", log_tool)]}

def run_tool(tool, tool_input):
    # TODO: for stage in ("PreToolUse", "PostToolUse"): build the event dict
    #   (hook_event_name, tool_name, tool_input), and for every hook whose matcher
    #   fully matches tool, call it with json.loads(json.dumps(event)).
    #   If it returns code 2, return f"BLOCKED ({msg})". At the end return "DONE".
    return None

for ex3_tool, ex3_input in [("Read", {"file_path": "src/app.py"}),
                            ("Read", {"file_path": ".env"}),
                            ("Bash", {"command": "pytest"})]:
    print(ex3_tool, "->", run_tool(ex3_tool, ex3_input))
print("logged:", ex3_log)
```

**Expected output**

```text
Read -> DONE
Read -> BLOCKED (.env holds secrets)
Bash -> DONE
logged: ['Read', 'Bash']
```

---

## Solutions

### Exercise 1: Block sudo

```python
def block_sudo(event):
    cmd = event.get("tool_input", {}).get("command", "")
    if "sudo" in cmd:
        return 2, "Blocked: sudo is not allowed"
    return 0, ""

for ex1_cmd in ("ls -la", "sudo apt install vim"):
    ex1_code, ex1_msg = block_sudo({"tool_input": {"command": ex1_cmd}})
    print(f"{ex1_cmd}: exit {ex1_code} {ex1_msg}".strip())
```

### Exercise 2: Which hooks match?

```python
EX2_HOOKS = [("Edit|Write", "format"), ("Edit", "lint"), (".*", "log")]

def matching(tool):
    return [name for matcher, name in EX2_HOOKS if re.fullmatch(matcher, tool)]

for ex2_tool in ("Edit", "Write", "Bash"):
    print(ex2_tool, "->", matching(ex2_tool))
```

### Exercise 3: Guard secrets, log the rest

```python
ex3_log = []

def protect_env(event):
    path = event["tool_input"].get("file_path", "")
    if path.endswith(".env"):
        return 2, ".env holds secrets"
    return 0, ""

def log_tool(event):
    ex3_log.append(event["tool_name"])
    return 0, ""

EX3_HOOKS = {"PreToolUse": [("Read|Edit", protect_env)],
             "PostToolUse": [(".*", log_tool)]}

def run_tool(tool, tool_input):
    for stage in ("PreToolUse", "PostToolUse"):
        event = {"hook_event_name": stage, "tool_name": tool, "tool_input": tool_input}
        for matcher, hook in EX3_HOOKS.get(stage, []):
            if re.fullmatch(matcher, tool):
                code, msg = hook(json.loads(json.dumps(event)))
                if code == 2:
                    return f"BLOCKED ({msg})"
    return "DONE"

for ex3_tool, ex3_input in [("Read", {"file_path": "src/app.py"}),
                            ("Read", {"file_path": ".env"}),
                            ("Bash", {"command": "pytest"})]:
    print(ex3_tool, "->", run_tool(ex3_tool, ex3_input))
print("logged:", ex3_log)
```
