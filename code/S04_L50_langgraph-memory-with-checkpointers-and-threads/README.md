# Lab for Lecture 50: LangGraph: memory with checkpointers & threads

Section 4: LangChain, LangGraph & LangSmith  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S04_L50_langgraph-memory-with-checkpointers-and-threads_lab_starter.py` (fill in the TODOs) and `S04_L50_langgraph-memory-with-checkpointers-and-threads_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

## Exercise 1: Save and load by thread

Finish the Saver class. Load returns the saved state for a thread, or a state with an empty messages list if the thread is new. Save stores the state under its thread ID.

**Starter code**

```python
class Saver:
    def __init__(self):
        self.store = {}
    def load(self, thread_id):
        # TODO: return the saved state, or {"messages": []} for a new thread
        return {"messages": []}
    def save(self, thread_id, state):
        # TODO: store state under thread_id
        pass

ex1_saver = Saver()
ex1_saver.save("a", {"messages": ["hello"]})
print("a:", ex1_saver.load("a"))
print("b:", ex1_saver.load("b"))
```

**Expected output**

```text
a: {'messages': ['hello']}
b: {'messages': []}
```

## Exercise 2: Remember across calls

Write chat: load the thread's messages, add the user message, get a reply from the node, save the messages with the reply, and return the reply. The counting node says which user message this is in the thread.

**Starter code**

```python
def count_node(msgs):
    ex2_n = sum(1 for m in msgs if m["role"] == "user")
    return "message " + str(ex2_n) + " in this thread"

def chat(saver, thread_id, text, node):
    # TODO: msgs = saved messages + {"role": "user", "content": text}
    # TODO: reply = node(msgs); save msgs + the assistant reply; return reply
    return ""

ex2_saver = Saver()
print("t1:", chat(ex2_saver, "t1", "hi", count_node))
print("t1:", chat(ex2_saver, "t1", "again", count_node))
print("t2:", chat(ex2_saver, "t2", "hello", count_node))
print("saved in t1:", len(ex2_saver.load("t1")["messages"]))
```

**Expected output**

```text
t1: message 1 in this thread
t1: message 2 in this thread
t2: message 1 in this thread
saved in t1: 4
```

## Exercise 3: A bot that remembers

Write color_node. It finds every user message containing my color is, and when the last message asks what is my color, it answers with the latest color. Otherwise it replies Noted. Run the five chats.

**Starter code**

```python
def color_node(msgs):
    # TODO: collect the word after "my color is " from each user message
    # TODO: if the last message asks "what is my color", answer
    #       "Your color is <latest>." or "I don't know your color yet."
    return "Noted!"

ex3_saver = Saver()
ex3_chats = [("t1", "My color is green"), ("t1", "What is my color?"),
             ("t2", "What is my color?"), ("t1", "My color is red"),
             ("t1", "What is my color?")]
for ex3_thread, ex3_text in ex3_chats:
    print(ex3_thread + ":", chat(ex3_saver, ex3_thread, ex3_text, color_node))
```

**Expected output**

```text
t1: Noted!
t1: Your color is green.
t2: I don't know your color yet.
t1: Noted!
t1: Your color is red.
```

---

## Solutions

### Exercise 1: Save and load by thread

```python
class Saver:
    def __init__(self):
        self.store = {}
    def load(self, thread_id):
        return self.store.get(thread_id, {"messages": []})
    def save(self, thread_id, state):
        self.store[thread_id] = state

ex1_saver = Saver()
ex1_saver.save("a", {"messages": ["hello"]})
print("a:", ex1_saver.load("a"))
print("b:", ex1_saver.load("b"))
```

### Exercise 2: Remember across calls

```python
def count_node(msgs):
    ex2_n = sum(1 for m in msgs if m["role"] == "user")
    return "message " + str(ex2_n) + " in this thread"

def chat(saver, thread_id, text, node):
    msgs = saver.load(thread_id)["messages"] + [{"role": "user", "content": text}]
    reply = node(msgs)
    saver.save(thread_id, {"messages": msgs + [{"role": "assistant", "content": reply}]})
    return reply

ex2_saver = Saver()
print("t1:", chat(ex2_saver, "t1", "hi", count_node))
print("t1:", chat(ex2_saver, "t1", "again", count_node))
print("t2:", chat(ex2_saver, "t2", "hello", count_node))
print("saved in t1:", len(ex2_saver.load("t1")["messages"]))
```

### Exercise 3: A bot that remembers

```python
def color_node(msgs):
    ex3_colors = [m["content"].lower().split("my color is ")[1] for m in msgs
                  if m["role"] == "user" and "my color is " in m["content"].lower()]
    if "what is my color" in msgs[-1]["content"].lower():
        if ex3_colors:
            return "Your color is " + ex3_colors[-1] + "."
        return "I don't know your color yet."
    return "Noted!"

ex3_saver = Saver()
ex3_chats = [("t1", "My color is green"), ("t1", "What is my color?"),
             ("t2", "What is my color?"), ("t1", "My color is red"),
             ("t1", "What is my color?")]
for ex3_thread, ex3_text in ex3_chats:
    print(ex3_thread + ":", chat(ex3_saver, ex3_thread, ex3_text, color_node))
```
