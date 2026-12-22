# Lab for Lecture 45: Calling an LLM API

Section 3: Large Language Models  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S03_L45_calling-an-llm-api_lab_starter.py` (fill in the TODOs) and `S03_L45_calling-an-llm-api_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only, no API key or network needed) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import json
from types import SimpleNamespace
```

## Exercise 1: Build a request

Build a request dictionary for the lesson's model with max tokens 100, temperature 0, the system prompt you are a friendly ML tutor, and one user message asking what a learning rate is. Print it as JSON with indent 2.

**Starter code**

```python
ex1_request = {
    "model": "claude-sonnet-5-5",
    # TODO: add max_tokens 100, temperature 0.0 and the system prompt
    # TODO: add messages: one user message "What is a learning rate?"
}
# TODO: print(json.dumps(ex1_request, indent=2))
```

**Expected output**

```text
{
  "model": "claude-sonnet-5-5",
  "max_tokens": 100,
  "temperature": 0.0,
  "system": "You are a friendly ML tutor.",
  "messages": [
    {
      "role": "user",
      "content": "What is a learning rate?"
    }
  ]
}
```

## Exercise 2: A fake client

Finish the fake client's create method so it returns an object shaped like the real response: content with one text block, a stop reason and token usage. Call it with the given request and print the text, stop reason and usage.

**Starter code**

```python
class FakeMessages:
    def create(self, model, max_tokens, messages, system="", temperature=1.0):
        question = messages[-1]["content"]
        text = "Fake answer to: " + question
        # TODO: return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
        #         stop_reason="end_turn", usage=SimpleNamespace(
        #         input_tokens=len(question.split()), output_tokens=len(text.split())))
        return None

class FakeClient:
    def __init__(self):
        self.messages = FakeMessages()

ex2_client = FakeClient()
ex2_request = {"model": "claude-sonnet-5-5", "max_tokens": 100,
               "messages": [{"role": "user", "content": "What is a learning rate?"}]}
ex2_resp = ex2_client.messages.create(**ex2_request)
# TODO: print the text, the stop reason and the token usage
```

**Expected output**

```text
text: Fake answer to: What is a learning rate?
stop: end_turn
tokens in/out: 5 8
```

## Exercise 3: Keep the conversation

The API remembers nothing between calls, so you resend the history. Write a function chat that adds the user turn, calls the client with the whole history, adds the reply, and returns it. Run two turns, then print the roles.

**Starter code**

```python
def chat(client, settings, history, user_text):
    # TODO: append {"role": "user", "content": user_text} to history
    # TODO: resp = client.messages.create(**settings, messages=history)
    # TODO: append the reply as an assistant turn and return it
    return ""

ex3_settings = {"model": "claude-sonnet-5-5", "max_tokens": 100, "system": "Be brief."}
ex3_history = []
print(chat(ex2_client, ex3_settings, ex3_history, "What is overfitting?"))
print(chat(ex2_client, ex3_settings, ex3_history, "How do I stop it?"))
print("turns:", len(ex3_history))
print("roles:", [m["role"] for m in ex3_history])
```

**Expected output**

```text
Fake answer to: What is overfitting?
Fake answer to: How do I stop it?
turns: 4
roles: ['user', 'assistant', 'user', 'assistant']
```

---

## Solutions

### Exercise 1: Build a request

```python
ex1_request = {
    "model": "claude-sonnet-5-5",
    "max_tokens": 100,
    "temperature": 0.0,
    "system": "You are a friendly ML tutor.",
    "messages": [{"role": "user", "content": "What is a learning rate?"}],
}
print(json.dumps(ex1_request, indent=2))
```

### Exercise 2: A fake client

```python
class FakeMessages:
    def create(self, model, max_tokens, messages, system="", temperature=1.0):
        question = messages[-1]["content"]
        text = "Fake answer to: " + question
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=len(question.split()),
                                  output_tokens=len(text.split())))

class FakeClient:
    def __init__(self):
        self.messages = FakeMessages()

ex2_client = FakeClient()
ex2_request = {"model": "claude-sonnet-5-5", "max_tokens": 100,
               "messages": [{"role": "user", "content": "What is a learning rate?"}]}
ex2_resp = ex2_client.messages.create(**ex2_request)
print("text:", ex2_resp.content[0].text)
print("stop:", ex2_resp.stop_reason)
print("tokens in/out:", ex2_resp.usage.input_tokens, ex2_resp.usage.output_tokens)
```

### Exercise 3: Keep the conversation

```python
def chat(client, settings, history, user_text):
    history.append({"role": "user", "content": user_text})
    resp = client.messages.create(**settings, messages=history)
    reply = resp.content[0].text
    history.append({"role": "assistant", "content": reply})
    return reply

ex3_settings = {"model": "claude-sonnet-5-5", "max_tokens": 100, "system": "Be brief."}
ex3_history = []
print(chat(ex2_client, ex3_settings, ex3_history, "What is overfitting?"))
print(chat(ex2_client, ex3_settings, ex3_history, "How do I stop it?"))
print("turns:", len(ex3_history))
print("roles:", [m["role"] for m in ex3_history])
```
