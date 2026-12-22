"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 60: Claude API: tool use (function calling) loop | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S05_L60_claude-api-tool-use-function-calling-loop_lab_solution.py
Needs: Python 3.10+ (standard library only)
"""
import json


# ======================================================================
# Exercise 1: Answer one tool_use
# Finish make_result. Run the function named in a tool_use block with
# its input, and return a tool_result block with the same id and the
# output as JSON text.
# Expected output:
#   tool_result toolu_07 {"city": "Austin", "temp_f": 75}
# ======================================================================
print("--- Exercise 1 ---")
EX_TEMPS = {"Dallas": 72, "Austin": 75}

def get_weather(city):
    return {"city": city, "temp_f": EX_TEMPS[city]}

EX_TOOLS = {"get_weather": get_weather}

def make_result(block):
    out = EX_TOOLS[block["name"]](**block["input"])
    return {"type": "tool_result", "tool_use_id": block["id"],
            "content": json.dumps(out)}

ex1_block = {"type": "tool_use", "id": "toolu_07", "name": "get_weather",
             "input": {"city": "Austin"}}
ex1_res = make_result(ex1_block)
print(ex1_res["type"], ex1_res["tool_use_id"], ex1_res["content"])


# ======================================================================
# Exercise 2: Two tool calls at once
# This reply asks for two tools in one turn. Finish run_tools so it
# answers every tool_use block, skipping text blocks, and returns one
# user message holding all the tool_result blocks.
# Expected output:
#   role: user | results: 2
#   toolu_a {"city": "Dallas", "temp_f": 72}
#   toolu_b {"city": "Austin", "temp_f": 75}
# ======================================================================
print("--- Exercise 2 ---")
ex2_resp = {"stop_reason": "tool_use", "content": [
    {"type": "text", "text": "I'll check both cities."},
    {"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {"city": "Dallas"}},
    {"type": "tool_use", "id": "toolu_b", "name": "get_weather", "input": {"city": "Austin"}},
]}

def run_tools(resp):
    results = [make_result(b) for b in resp["content"] if b["type"] == "tool_use"]
    return {"role": "user", "content": results}

ex2_msg = run_tools(ex2_resp)
print("role:", ex2_msg["role"], "| results:", len(ex2_msg["content"]))
for ex2_r in ex2_msg["content"]:
    print(ex2_r["tool_use_id"], ex2_r["content"])


# ======================================================================
# Exercise 3: The full loop
# Write tool_loop. Call the scripted model, and while it asks for tools,
# run each tool_use block and send the results back as tool_result
# blocks. Stop at end_turn, or after max_rounds, and return the answer
# and history.
# Expected output:
#   call: add {'a': 2, 'b': 3} -> 5
#   call: multiply {'a': 5, 'b': 4} -> 20
#   final: (2 + 3) * 4 = 20
#   history: 6 messages
#   roles: user assistant user assistant user assistant
# ======================================================================
print("--- Exercise 3 ---")
EX3_SCRIPT = iter([
    {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"a": 2, "b": 3}}]},
    {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_2", "name": "multiply", "input": {"a": 5, "b": 4}}]},
    {"stop_reason": "end_turn", "content": [{"type": "text", "text": "(2 + 3) * 4 = 20"}]},
])
EX3_TOOLS = {"add": lambda a, b: a + b, "multiply": lambda a, b: a * b}

def ex3_create(messages):           # stands in for client.messages.create(...)
    return next(EX3_SCRIPT)

def tool_loop(question, max_rounds=5):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_rounds):
        resp = ex3_create(messages)
        messages.append({"role": "assistant", "content": resp["content"]})
        if resp["stop_reason"] != "tool_use":
            return resp["content"][0]["text"], messages
        results = []
        for b in resp["content"]:
            if b["type"] == "tool_use":
                out = EX3_TOOLS[b["name"]](**b["input"])
                print("call:", b["name"], b["input"], "->", out)
                results.append({"type": "tool_result", "tool_use_id": b["id"],
                                "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    return "no answer", messages

ex3_answer, ex3_history = tool_loop("What is (2 + 3) * 4?")
print("final:", ex3_answer)
print("history:", len(ex3_history), "messages")
print("roles:", " ".join(m["role"] for m in ex3_history))
