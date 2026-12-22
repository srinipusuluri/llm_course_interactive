"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 56: Claude Code slash commands & subagents | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S05_L56_claude-code-slash-commands-and-subagents_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""

# ======================================================================
# Exercise 1: Expand a command
# Finish expand so it takes a typed line like slash explain recursion,
# finds the template for the command name and replaces $ARGUMENTS with
# the argument. Expand two typed commands.
# Expected output:
#   Explain recursion in simple words, with one example.
#   Fix GitHub issue 42. Write a failing test, then fix it.
# ======================================================================
print("--- Exercise 1 ---")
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


# ======================================================================
# Exercise 2: Read a subagent file
# Finish parse_agent. Split the text on the three dashes into
# frontmatter and body, turn each key colon value line into a dictionary
# entry, and return the settings and the stripped body.
# Expected output:
#   name  : test-runner
#   tools : ['Bash', 'Read']
#   prompt: Run the tests. Report only the failing ones, with the error line.
# ======================================================================
print("--- Exercise 2 ---")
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


# ======================================================================
# Exercise 3: Only a summary comes back
# Finish allowed and run_subagent. The subagent keeps every step in its
# own private context, allows only the tools in its list, and returns
# just one summary line. The main conversation grows by one message.
# Expected output:
#   test-runner: 2 allowed, 2 denied (4 steps kept private)
#   main conversation messages: 2
# ======================================================================
print("--- Exercise 3 ---")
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
