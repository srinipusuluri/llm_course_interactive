# Lab for Lecture 58: Claude Code permissions & settings

Section 5: Claude Code  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S05_L58_claude-code-permissions-and-settings_lab_starter.py` (fill in the TODOs) and `S05_L58_claude-code-permissions-and-settings_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ (standard library only) (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import fnmatch
```

## Exercise 1: Split a rule

Finish split_rule so it turns a rule like Bash with npm run test colon star into the tool name and the pattern, without the brackets. The loop also says whether each rule is a prefix rule.

**Starter code**

```python
def split_rule(rule):
    # TODO: tool, _, rest = rule.partition("("); the pattern is rest without the last )
    return rule, ""

for ex1_rule in ("Bash(npm run test:*)", "Read(./src/**)", "Bash(git status)"):
    ex1_tool, ex1_pat = split_rule(ex1_rule)
    ex1_kind = "prefix rule" if ex1_pat.endswith(":*") else "exact or glob"
    print(ex1_tool, "|", ex1_pat, "|", ex1_kind)
```

**Expected output**

```text
Bash | npm run test:* | prefix rule
Read | ./src/** | exact or glob
Bash | git status | exact or glob
```

## Exercise 2: Deny beats allow

Finish decide. Check the deny list, then ask, then allow, and return the first level with a matching rule, or ask if nothing matches. All git commands are allowed, but a forced push must be denied.

**Starter code**

```python
def rule_matches(rule, tool, arg):
    r_tool, pat = split_rule(rule)
    if r_tool != tool:
        return False
    if pat.endswith(":*"):
        return arg.startswith(pat[:-2])
    return fnmatch.fnmatch(arg, pat)

EX2_SETTINGS = {"allow": ["Bash(git:*)"],
                "ask": ["Bash(git push:*)"],
                "deny": ["Bash(git push --force:*)"]}

def decide(settings, tool, arg):
    # TODO: for level in ("deny", "ask", "allow"): if any rule in settings[level]
    #       matches, return level. If none matched, return "ask".
    return "allow"

for ex2_cmd in ("git status", "git push origin main", "git push --force origin main", "ls"):
    print(ex2_cmd, "->", decide(EX2_SETTINGS, "Bash", ex2_cmd))
```

**Expected output**

```text
git status -> allow
git push origin main -> ask
git push --force origin main -> deny
ls -> ask
```

## Exercise 3: Stack the settings files

Write merge, which combines the allow, ask and deny lists of several settings files into one. Then decide four calls with the merged rules. A deny in any file wins, even over an allow in another file.

**Starter code**

```python
EX3_FILES = [
    {"allow": ["Bash(npm run test:*)"], "deny": ["Read(./.env)"]},  # project
    {"allow": ["Bash(curl:*)"]},                                     # personal
    {"deny": ["Bash(curl:*)"], "ask": ["Bash(npm publish:*)"]},     # global
]

def merge(files):
    merged = {"allow": [], "ask": [], "deny": []}
    # TODO: for every file, extend each of the three lists with that file's rules
    #       (a file may leave a list out, so use f.get(level, []))
    return merged

ex3_merged = merge(EX3_FILES)
print("rules:", ", ".join(f"{k} {len(v)}" for k, v in ex3_merged.items()))
for ex3_tool, ex3_arg in [("Bash", "npm run test:unit"), ("Bash", "curl http://example.com"),
                         ("Read", "./.env"), ("Bash", "npm publish")]:
    print(f"{ex3_tool}({ex3_arg}) -> {decide(ex3_merged, ex3_tool, ex3_arg)}")
```

**Expected output**

```text
rules: allow 2, ask 1, deny 2
Bash(npm run test:unit) -> allow
Bash(curl http://example.com) -> deny
Read(./.env) -> deny
Bash(npm publish) -> ask
```

---

## Solutions

### Exercise 1: Split a rule

```python
def split_rule(rule):
    tool, _, rest = rule.partition("(")
    return tool, rest[:-1]

for ex1_rule in ("Bash(npm run test:*)", "Read(./src/**)", "Bash(git status)"):
    ex1_tool, ex1_pat = split_rule(ex1_rule)
    ex1_kind = "prefix rule" if ex1_pat.endswith(":*") else "exact or glob"
    print(ex1_tool, "|", ex1_pat, "|", ex1_kind)
```

### Exercise 2: Deny beats allow

```python
def rule_matches(rule, tool, arg):
    r_tool, pat = split_rule(rule)
    if r_tool != tool:
        return False
    if pat.endswith(":*"):
        return arg.startswith(pat[:-2])
    return fnmatch.fnmatch(arg, pat)

EX2_SETTINGS = {"allow": ["Bash(git:*)"],
                "ask": ["Bash(git push:*)"],
                "deny": ["Bash(git push --force:*)"]}

def decide(settings, tool, arg):
    for level in ("deny", "ask", "allow"):
        if any(rule_matches(r, tool, arg) for r in settings.get(level, [])):
            return level
    return "ask"

for ex2_cmd in ("git status", "git push origin main", "git push --force origin main", "ls"):
    print(ex2_cmd, "->", decide(EX2_SETTINGS, "Bash", ex2_cmd))
```

### Exercise 3: Stack the settings files

```python
EX3_FILES = [
    {"allow": ["Bash(npm run test:*)"], "deny": ["Read(./.env)"]},  # project
    {"allow": ["Bash(curl:*)"]},                                     # personal
    {"deny": ["Bash(curl:*)"], "ask": ["Bash(npm publish:*)"]},     # global
]

def merge(files):
    merged = {"allow": [], "ask": [], "deny": []}
    for f in files:
        for level in merged:
            merged[level].extend(f.get(level, []))
    return merged

ex3_merged = merge(EX3_FILES)
print("rules:", ", ".join(f"{k} {len(v)}" for k, v in ex3_merged.items()))
for ex3_tool, ex3_arg in [("Bash", "npm run test:unit"), ("Bash", "curl http://example.com"),
                         ("Read", "./.env"), ("Bash", "npm publish")]:
    print(f"{ex3_tool}({ex3_arg}) -> {decide(ex3_merged, ex3_tool, ex3_arg)}")
```
