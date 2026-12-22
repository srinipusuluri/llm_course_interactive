# Lab for Lecture 60: Claude API: tool use (function calling) loop

Section 5: Claude Code  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S05_L60_claude-api-tool-use-function-calling-loop_lab_starter.py` (fill in the TODOs) and `S05_L60_claude-api-tool-use-function-calling-loop_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import json
```

## Exercise 1: Answer one tool_use

Finish make_result. Run the function named in a tool_use block with its input, and return a tool_result block with the same id and the output as JSON text.

**Starter code**

```python
EX_TEMPS = {"Dallas": 72, "Austin": 75}

def get_weather(city):
    return {"city": city, "temp_f": EX_TEMPS[city]}

EX_TOOLS = {"get_weather": get_weather}

def make_result(block):
    # TODO: out = EX_TOOLS[block["name"]](**block["input"])
    # TODO: return {"type": "tool_result", "tool_use_id": block["id"],
    #              "content": json.dumps(out)}
    return {"type": "tool_result", "tool_use_id": None, "content": ""}

ex1_block = {"type": "tool_use", "id": "toolu_07", "name": "get_weather",
             "input": {"city": "Austin"}}
ex1_res = make_result(ex1_block)
print(ex1_res["type"], ex1_res["tool_use_id"], ex1_res["content"])
```

**Expected output**

```text
tool_result toolu_07 {"city": "Austin", "temp_f": 75}
```

## Exercise 2: Two tool calls at once

This reply asks for two tools in one turn. Finish run_tools so it answers every tool_use block, skipping text blocks, and returns one user message holding all the tool_result blocks.

**Starter code**

```python
ex2_resp = {"stop_reason": "tool_use", "content": [
    {"type": "text", "text": "I'll check both cities."},
    {"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {"city": "Dallas"}},
    {"type": "tool_use", "id": "toolu_b", "name": "get_weather", "input": {"city": "Austin"}},
]}

def run_tools(resp):
    # TODO: results = [make_result(b) for b in resp["content"] if b["type"] == "tool_use"]
    results = []
    return {"role": "user", "content": results}

ex2_msg = run_tools(ex2_resp)
print("role:", ex2_msg["role"], "| results:", len(ex2_msg["content"]))
for ex2_r in ex2_msg["content"]:
    print(ex2_r["tool_use_id"], ex2_r["content"])
```

**Expected output**

```text
role: user | results: 2
toolu_a {"city": "Dallas", "temp_f": 72}
toolu_b {"city": "Austin", "temp_f": 75}
```

## Exercise 3: The full loop

Write tool_loop. Call the scripted model, and while it asks for tools, run each tool_use block and send the results back as tool_result blocks. Stop at end_turn, or after max_rounds, and return the answer and history.

**Starter code**

```python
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
    # TODO: repeat up to max_rounds times:
    #   resp = ex3_create(messages); append {"role": "assistant", "content": resp["content"]}
    #   if resp["stop_reason"] != "tool_use": return resp["content"][0]["text"], messages
    #   for each tool_use block: out = EX3_TOOLS[name](**input),
    #     print("call:", name, input, "->", out), make a tool_result block
    #   append {"role": "user", "content": results}
    return "no answer", messages

ex3_answer, ex3_history = tool_loop("What is (2 + 3) * 4?")
print("final:", ex3_answer)
print("history:", len(ex3_history), "messages")
print("roles:", " ".join(m["role"] for m in ex3_history))
```

**Expected output**

```text
call: add {'a': 2, 'b': 3} -> 5
call: multiply {'a': 5, 'b': 4} -> 20
final: (2 + 3) * 4 = 20
history: 6 messages
roles: user assistant user assistant user assistant
```

---

## Solutions

### Exercise 1: Answer one tool_use

```python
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
```

### Exercise 2: Two tool calls at once

```python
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
```

### Exercise 3: The full loop

```python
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
```
