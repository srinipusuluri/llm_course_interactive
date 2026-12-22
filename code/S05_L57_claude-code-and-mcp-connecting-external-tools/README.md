# Lab for Lecture 57: Claude Code + MCP: connecting external tools

Section 5: Claude Code  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S05_L57_claude-code-and-mcp-connecting-external-tools_lab_starter.py` (fill in the TODOs) and `S05_L57_claude-code-and-mcp-connecting-external-tools_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import json
```

## Exercise 1: Advertise two tools

Finish list_tools so it returns a dictionary with a tools list. Each entry holds the tool's name, description and input schema, but not the Python function. The loop prints what a client would discover.

**Starter code**

```python
EX_SCHEMA = {"type": "object",
             "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
             "required": ["a", "b"]}
EX_TOOLS = {
    "add": {"fn": lambda a, b: a + b, "description": "Add two numbers",
            "inputSchema": EX_SCHEMA},
    "multiply": {"fn": lambda a, b: a * b, "description": "Multiply two numbers",
                 "inputSchema": EX_SCHEMA},
}

def list_tools():
    # TODO: return {"tools": [{"name": ..., "description": ..., "inputSchema": ...}, ...]}
    return {"tools": []}

for ex1_t in list_tools()["tools"]:
    print(ex1_t["name"], "-", ex1_t["description"], "- needs", ex1_t["inputSchema"]["required"])
```

**Expected output**

```text
add - Add two numbers - needs ['a', 'b']
multiply - Multiply two numbers - needs ['a', 'b']
```

## Exercise 2: Run a tools/call

Finish call_tool. Look up the tool by name, call its function with the arguments, and wrap the answer as one content block of type text. Then build the full JSON-RPC response for a multiply call with 6 and 7.

**Starter code**

```python
def call_tool(params):
    # TODO: out = EX_TOOLS[params["name"]]["fn"](**params["arguments"])
    # TODO: return {"content": [{"type": "text", "text": str(out)}]}
    return {"content": []}

ex2_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
           "params": {"name": "multiply", "arguments": {"a": 6, "b": 7}}}
ex2_resp = {"jsonrpc": "2.0", "id": ex2_req["id"], "result": call_tool(ex2_req["params"])}
print(json.dumps(ex2_resp))
print("content blocks:", len(ex2_resp["result"]["content"]))
```

**Expected output**

```text
{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "42"}]}}
content blocks: 1
```

## Exercise 3: A server with errors

Write serve. Answer tools/list and tools/call. Reply with error code minus 32602, Invalid params, when a required argument is missing, and minus 32601, Method not found, for any other method.

**Starter code**

```python
def serve(req):
    base = {"jsonrpc": "2.0", "id": req["id"]}
    # TODO: tools/list -> {**base, "result": list_tools()}
    # TODO: tools/call -> if a name in the tool's inputSchema["required"] is missing
    #   from the arguments: {**base, "error": {"code": -32602, "message": "Invalid params"}}
    #   otherwise {**base, "result": call_tool(req["params"])}
    # TODO: any other method -> error -32601 "Method not found"
    return {**base, "result": None}

ex3_requests = [
    {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
     "params": {"name": "add", "arguments": {"a": 5, "b": 8}}},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
     "params": {"name": "add", "arguments": {"a": 5}}},
    {"jsonrpc": "2.0", "id": 4, "method": "prompts/list"},
]
for ex3_req in ex3_requests:
    ex3_resp = serve(ex3_req)
    if "error" in ex3_resp:
        print(ex3_resp["id"], "error", ex3_resp["error"]["code"], ex3_resp["error"]["message"])
    elif ex3_resp["result"] is None:
        print(ex3_resp["id"], "no answer yet")
    elif "tools" in ex3_resp["result"]:
        print(ex3_resp["id"], "tools", [t["name"] for t in ex3_resp["result"]["tools"]])
    else:
        print(ex3_resp["id"], "text", ex3_resp["result"]["content"][0]["text"])
```

**Expected output**

```text
1 tools ['add', 'multiply']
2 text 13
3 error -32602 Invalid params
4 error -32601 Method not found
```

---

## Solutions

### Exercise 1: Advertise two tools

```python
EX_SCHEMA = {"type": "object",
             "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
             "required": ["a", "b"]}
EX_TOOLS = {
    "add": {"fn": lambda a, b: a + b, "description": "Add two numbers",
            "inputSchema": EX_SCHEMA},
    "multiply": {"fn": lambda a, b: a * b, "description": "Multiply two numbers",
                 "inputSchema": EX_SCHEMA},
}

def list_tools():
    return {"tools": [{"name": n, "description": t["description"],
                       "inputSchema": t["inputSchema"]} for n, t in EX_TOOLS.items()]}

for ex1_t in list_tools()["tools"]:
    print(ex1_t["name"], "-", ex1_t["description"], "- needs", ex1_t["inputSchema"]["required"])
```

### Exercise 2: Run a tools/call

```python
def call_tool(params):
    out = EX_TOOLS[params["name"]]["fn"](**params["arguments"])
    return {"content": [{"type": "text", "text": str(out)}]}

ex2_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
           "params": {"name": "multiply", "arguments": {"a": 6, "b": 7}}}
ex2_resp = {"jsonrpc": "2.0", "id": ex2_req["id"], "result": call_tool(ex2_req["params"])}
print(json.dumps(ex2_resp))
print("content blocks:", len(ex2_resp["result"]["content"]))
```

### Exercise 3: A server with errors

```python
def serve(req):
    base = {"jsonrpc": "2.0", "id": req["id"]}
    if req["method"] == "tools/list":
        return {**base, "result": list_tools()}
    if req["method"] == "tools/call":
        p = req["params"]
        need = EX_TOOLS[p["name"]]["inputSchema"]["required"]
        if not all(k in p["arguments"] for k in need):
            return {**base, "error": {"code": -32602, "message": "Invalid params"}}
        return {**base, "result": call_tool(p)}
    return {**base, "error": {"code": -32601, "message": "Method not found"}}

ex3_requests = [
    {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
     "params": {"name": "add", "arguments": {"a": 5, "b": 8}}},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
     "params": {"name": "add", "arguments": {"a": 5}}},
    {"jsonrpc": "2.0", "id": 4, "method": "prompts/list"},
]
for ex3_req in ex3_requests:
    ex3_resp = serve(ex3_req)
    if "error" in ex3_resp:
        print(ex3_resp["id"], "error", ex3_resp["error"]["code"], ex3_resp["error"]["message"])
    elif ex3_resp["result"] is None:
        print(ex3_resp["id"], "no answer yet")
    elif "tools" in ex3_resp["result"]:
        print(ex3_resp["id"], "tools", [t["name"] for t in ex3_resp["result"]["tools"]])
    else:
        print(ex3_resp["id"], "text", ex3_resp["result"]["content"][0]["text"])
```
