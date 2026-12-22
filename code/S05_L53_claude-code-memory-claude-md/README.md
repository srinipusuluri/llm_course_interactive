# Lab for Lecture 53: Claude Code memory: CLAUDE.md

Section 5: Claude Code  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S05_L53_claude-code-memory-claude-md_lab_starter.py` (fill in the TODOs) and `S05_L53_claude-code-memory-claude-md_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import re
```

## Exercise 1: Layer the memory

Write combine, which joins the memory layers in order with a new line, and estimate_tokens, which divides the length by 4 with whole number division. Print the memory, then its characters and tokens.

**Starter code**

```python
def combine(layers):
    # TODO: join the layers with a new line
    return ""

def estimate_tokens(text):
    # TODO: return len(text) // 4
    return 0

ex1_personal = "- Explain changes briefly."
ex1_project = "- Test: npm test\n- Use 2-space indents."
ex1_memory = combine([ex1_personal, ex1_project])
print(ex1_memory)
print("characters:", len(ex1_memory), "tokens:", estimate_tokens(ex1_memory))
```

**Expected output**

```text
- Explain changes briefly.
- Test: npm test
- Use 2-space indents.
characters: 66 tokens: 16
```

## Exercise 2: Inline one import

Write expand_once. Find each at sign followed by a path ending in .md, and replace it with that file's text from the files dictionary. Print the expanded project memory.

**Starter code**

```python
ex2_files = {
    "CLAUDE.md": "# App\n@docs/test.md\n- Keep PRs small.",
    "docs/test.md": "- Test: npm test",
}

def expand_once(text, files):
    # TODO: re.sub(r"@(\S+[.]md)", ..., text) using files[path] for each match
    return text

print(expand_once(ex2_files["CLAUDE.md"], ex2_files))
```

**Expected output**

```text
# App
- Test: npm test
- Keep PRs small.
```

## Exercise 3: Guard against loops

a.md imports b.md and b.md imports a.md. Write expand_all, which inlines imports again and again, but returns already loaded and the path for a file it has seen. Print the result and how many files were loaded.

**Starter code**

```python
ex3_files = {"a.md": "A rules\n@b.md", "b.md": "B rules\n@a.md"}

def expand_all(path, files, seen):
    # TODO: if path is in seen, return "(already loaded: " + path + ")"
    # TODO: add path to seen, then re.sub each @path with expand_all(...)
    return files[path]

ex3_seen = set()
print(expand_all("a.md", ex3_files, ex3_seen))
print("files loaded:", len(ex3_seen))
```

**Expected output**

```text
A rules
B rules
(already loaded: a.md)
files loaded: 2
```

---

## Solutions

### Exercise 1: Layer the memory

```python
def combine(layers):
    return "\n".join(layers)

def estimate_tokens(text):
    return len(text) // 4

ex1_personal = "- Explain changes briefly."
ex1_project = "- Test: npm test\n- Use 2-space indents."
ex1_memory = combine([ex1_personal, ex1_project])
print(ex1_memory)
print("characters:", len(ex1_memory), "tokens:", estimate_tokens(ex1_memory))
```

### Exercise 2: Inline one import

```python
ex2_files = {
    "CLAUDE.md": "# App\n@docs/test.md\n- Keep PRs small.",
    "docs/test.md": "- Test: npm test",
}

def expand_once(text, files):
    return re.sub(r"@(\S+[.]md)", lambda m: files[m.group(1)], text)

print(expand_once(ex2_files["CLAUDE.md"], ex2_files))
```

### Exercise 3: Guard against loops

```python
ex3_files = {"a.md": "A rules\n@b.md", "b.md": "B rules\n@a.md"}

def expand_all(path, files, seen):
    if path in seen:
        return "(already loaded: " + path + ")"
    seen.add(path)
    return re.sub(r"@(\S+[.]md)", lambda m: expand_all(m.group(1), files, seen),
                  files[path])

ex3_seen = set()
print(expand_all("a.md", ex3_files, ex3_seen))
print("files loaded:", len(ex3_seen))
```
