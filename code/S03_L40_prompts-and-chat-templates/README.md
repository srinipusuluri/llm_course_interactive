# Lab for Lecture 40: Prompts & chat templates

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L40_prompts-and-chat-templates_lab_starter.py` (fill in the TODOs) and `S03_L40_prompts-and-chat-templates_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

## Exercise 1: A tiny translation chat

Make a messages list with a system message saying translate English to French, then one example: the user says cat, the assistant says chat. Add the user question dog. Print the number of messages and the list of roles.

**Starter code**

```python
ex1_messages = [{"role": "system", "content": "Translate English to French."}]
# TODO: append the example user turn 'cat' and assistant turn 'chat'
# TODO: append the user question 'dog'
print("messages:", len(ex1_messages))
print("roles:", [m["role"] for m in ex1_messages])
```

**Expected output**

```text
messages: 4
roles: ['system', 'user', 'assistant', 'user']
```

## Exercise 2: A few-shot builder

Write a function build_chat that takes a system text, a list of example pairs and a question, and returns the messages list. Use it for a sport or tech topic labeller with two examples, and print each message with its role.

**Starter code**

```python
def build_chat(system, examples, question):
    msgs = [{"role": "system", "content": system}]
    # TODO: for each (text, label), add a user turn then an assistant turn
    # TODO: add the final user question
    return msgs

ex2_chat = build_chat("Label the topic: sport or tech. One word.",
                      [("The striker scored twice.", "sport"),
                       ("New GPU doubles speed.", "tech")],
                      "The match went to penalties.")
for ex2_m in ex2_chat:
    print(f"[{ex2_m['role']}] {ex2_m['content']}")
```

**Expected output**

```text
[system] Label the topic: sport or tech. One word.
[user] The striker scored twice.
[assistant] sport
[user] New GPU doubles speed.
[assistant] tech
[user] The match went to penalties.
```

## Exercise 3: Your own chat template

Write a function render that turns messages into one string: each line is the role with a capital letter, a colon and the content. End with a line Assistant colon, the cue for the model to answer. Print it and its length.

**Starter code**

```python
def render(messages):
    # TODO: one line per message: role.capitalize() + ": " + content
    # TODO: join with newlines and add a last line "Assistant:"
    return ""

ex3_text = render(build_chat("Answer yes or no.", [("Is ice cold?", "yes")],
                             "Is fire cold?"))
print(ex3_text)
print("characters:", len(ex3_text))
```

**Expected output**

```text
System: Answer yes or no.
User: Is ice cold?
Assistant: yes
User: Is fire cold?
Assistant:
characters: 90
```

---

## Solutions

### Exercise 1: A tiny translation chat

```python
ex1_messages = [{"role": "system", "content": "Translate English to French."}]
ex1_messages.append({"role": "user", "content": "cat"})
ex1_messages.append({"role": "assistant", "content": "chat"})
ex1_messages.append({"role": "user", "content": "dog"})
print("messages:", len(ex1_messages))
print("roles:", [m["role"] for m in ex1_messages])
```

### Exercise 2: A few-shot builder

```python
def build_chat(system, examples, question):
    msgs = [{"role": "system", "content": system}]
    for text, label in examples:
        msgs.append({"role": "user", "content": text})
        msgs.append({"role": "assistant", "content": label})
    msgs.append({"role": "user", "content": question})
    return msgs

ex2_chat = build_chat("Label the topic: sport or tech. One word.",
                      [("The striker scored twice.", "sport"),
                       ("New GPU doubles speed.", "tech")],
                      "The match went to penalties.")
for ex2_m in ex2_chat:
    print(f"[{ex2_m['role']}] {ex2_m['content']}")
```

### Exercise 3: Your own chat template

```python
def render(messages):
    lines = [m["role"].capitalize() + ": " + m["content"] for m in messages]
    return "\n".join(lines) + "\nAssistant:"

ex3_text = render(build_chat("Answer yes or no.", [("Is ice cold?", "yes")],
                             "Is fire cold?"))
print(ex3_text)
print("characters:", len(ex3_text))
```
