"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 59: Claude Agent SDK: Claude Code as a library | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S05_L59_claude-agent-sdk-claude-code-as-a-library_lab_solution.py
Needs: Python 3.10+ (standard library only)
"""
import asyncio


# ======================================================================
# Exercise 1: Read a stream
# ex1_stream is an async generator that yields three progress messages.
# Finish ex1_main: use async for to read the stream and print each
# message with its number, starting at 1.
# Expected output:
#   1. Reading app.py
#   2. Running the tests
#   3. All 5 tests pass
# ======================================================================
print("--- Exercise 1 ---")
async def ex1_stream():
    yield "Reading app.py"
    await asyncio.sleep(0)
    yield "Running the tests"
    yield "All 5 tests pass"

async def ex1_main():
    n = 0
    async for msg in ex1_stream():
        n += 1
        print(f"{n}. {msg}")

asyncio.run(ex1_main())


# ======================================================================
# Exercise 2: Handle each message type
# The stand-in agent only uses tools that are allowed. Finish ex2_main:
# run it with Read and Edit allowed, and print text, tool, or done lines
# depending on each message's type, using isinstance.
# Expected output:
#   text: Planning the fix.
#   tool: Read
#   tool: Edit
#   done: fixed 1 test (cost 0.02 USD)
# ======================================================================
print("--- Exercise 2 ---")
class TextMsg:
    def __init__(self, text): self.text = text
class ToolMsg:
    def __init__(self, name): self.name = name
class DoneMsg:
    def __init__(self, result, cost): self.result, self.cost = result, cost

async def ex2_query(prompt, allowed_tools):
    yield TextMsg("Planning the fix.")
    for name in ("Read", "Bash", "Edit"):
        if name in allowed_tools:
            yield ToolMsg(name)
    yield DoneMsg("fixed 1 test", 0.02)

async def ex2_main():
    async for msg in ex2_query("Fix the test", ["Read", "Edit"]):
        if isinstance(msg, TextMsg):
            print("text:", msg.text)
        elif isinstance(msg, ToolMsg):
            print("tool:", msg.name)
        else:
            print("done:", msg.result, f"(cost {msg.cost} USD)")

asyncio.run(ex2_main())


# ======================================================================
# Exercise 3: Cap the tool uses
# Write run_agent. It reads the ex2_query stream, counts tool uses, and
# stops early once they go over max_tools. Otherwise it returns the
# final result and cost. Run it twice and add up the cost of the
# finished runs.
# Expected output:
#   Read, Bash, Edit -> stopped after 2 tool uses
#   Read -> fixed 1 test
#   total cost: 0.02 USD
# ======================================================================
print("--- Exercise 3 ---")
async def run_agent(allowed_tools, max_tools):
    used = 0
    async for msg in ex2_query("Fix the test", allowed_tools):
        if isinstance(msg, ToolMsg):
            used += 1
            if used > max_tools:
                return (f"stopped after {max_tools} tool uses", 0.0)
        elif isinstance(msg, DoneMsg):
            return (msg.result, msg.cost)
    return ("not done", 0.0)

ex3_total = 0.0
for ex3_tools in (["Read", "Bash", "Edit"], ["Read"]):
    ex3_result, ex3_cost = asyncio.run(run_agent(ex3_tools, max_tools=2))
    ex3_total += ex3_cost
    print(", ".join(ex3_tools), "->", ex3_result)
print("total cost:", round(ex3_total, 4), "USD")
