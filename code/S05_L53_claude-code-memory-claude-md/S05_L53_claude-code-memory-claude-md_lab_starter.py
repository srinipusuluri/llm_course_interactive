"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 53: Claude Code memory: CLAUDE.md | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S05_L53_claude-code-memory-claude-md_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""
import re


# ======================================================================
# Exercise 1: Layer the memory
# Write combine, which joins the memory layers in order with a new line,
# and estimate_tokens, which divides the length by 4 with whole number
# division. Print the memory, then its characters and tokens.
# Expected output:
#   - Explain changes briefly.
#   - Test: npm test
#   - Use 2-space indents.
#   characters: 66 tokens: 16
# ======================================================================
print("--- Exercise 1 ---")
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


# ======================================================================
# Exercise 2: Inline one import
# Write expand_once. Find each at sign followed by a path ending in .md,
# and replace it with that file's text from the files dictionary. Print
# the expanded project memory.
# Expected output:
#   # App
#   - Test: npm test
#   - Keep PRs small.
# ======================================================================
print("--- Exercise 2 ---")
ex2_files = {
    "CLAUDE.md": "# App\n@docs/test.md\n- Keep PRs small.",
    "docs/test.md": "- Test: npm test",
}

def expand_once(text, files):
    # TODO: re.sub(r"@(\S+[.]md)", ..., text) using files[path] for each match
    return text

print(expand_once(ex2_files["CLAUDE.md"], ex2_files))


# ======================================================================
# Exercise 3: Guard against loops
# a.md imports b.md and b.md imports a.md. Write expand_all, which
# inlines imports again and again, but returns already loaded and the
# path for a file it has seen. Print the result and how many files were
# loaded.
# Expected output:
#   A rules
#   B rules
#   (already loaded: a.md)
#   files loaded: 2
# ======================================================================
print("--- Exercise 3 ---")
ex3_files = {"a.md": "A rules\n@b.md", "b.md": "B rules\n@a.md"}

def expand_all(path, files, seen):
    # TODO: if path is in seen, return "(already loaded: " + path + ")"
    # TODO: add path to seen, then re.sub each @path with expand_all(...)
    return files[path]

ex3_seen = set()
print(expand_all("a.md", ex3_files, ex3_seen))
print("files loaded:", len(ex3_seen))
