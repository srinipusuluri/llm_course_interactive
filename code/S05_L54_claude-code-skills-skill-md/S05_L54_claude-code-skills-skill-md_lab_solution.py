"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 54: Claude Code skills: SKILL.md | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S05_L54_claude-code-skills-skill-md_lab_solution.py
Needs: Python 3.10+ (standard library only)
"""

# ======================================================================
# Exercise 1: Read the frontmatter
# Write read_front, which splits a SKILL.md text on the three dashes and
# returns the frontmatter as a dictionary. Print the skill's name and
# description.
# Expected output:
#   name: commit-helper
#   description: Write clear git commit messages.
# ======================================================================
print("--- Exercise 1 ---")
ex1_md = "---\nname: commit-helper\ndescription: Write clear git commit messages.\n---\n1. Read the diff."

def read_front(md):
    _, front, _ = md.split("---", 2)
    meta = {}
    for line in front.strip().splitlines():
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta

ex1_meta = read_front(ex1_md)
print("name:", ex1_meta.get("name"))
print("description:", ex1_meta.get("description"))


# ======================================================================
# Exercise 2: Score each skill
# Write overlap, which counts the words a request shares with a
# description, ignoring case, punctuation and the filler words. Print
# the score of each skill for the request.
# Expected output:
#   pdf-tools 0
#   test-runner 3
# ======================================================================
print("--- Exercise 2 ---")
ex2_skills = {"pdf-tools": "Fill and merge PDF forms and files.",
              "test-runner": "Run the unit tests and fix failing tests."}
ex2_stop = {"the", "and", "a", "my", "please"}

def overlap(request, description):
    def words(t):
        return {w.strip(".,?!").lower() for w in t.split()} - ex2_stop
    return len(words(request) & words(description))

ex2_request = "Please run the failing tests."
for name, desc in ex2_skills.items():
    print(name, overlap(ex2_request, desc))


# ======================================================================
# Exercise 3: Count the token cost
# Descriptions are always loaded, and a body loads only when picked.
# Using four characters per token, print the always loaded tokens, then
# the total for each request.
# Expected output:
#   always loaded: 11 tokens
#   fix my unit tests -> 24 tokens
#   tell me a joke -> 11 tokens
# ======================================================================
print("--- Exercise 3 ---")
ex3_skills = [
    ("Fill and merge PDF forms.", "1. Open the PDF. 2. Fill each field. 3. Save a copy."),
    ("Run and fix unit tests.", "1. Run pytest. 2. Read the first failure. 3. Fix it."),
]

def tokens(text):
    return len(text) // 4

ex3_always = sum(tokens(desc) for desc, body in ex3_skills)
print("always loaded:", ex3_always, "tokens")

for ex3_req, ex3_pick in [("fix my unit tests", 1), ("tell me a joke", None)]:
    ex3_total = ex3_always
    if ex3_pick is not None:
        ex3_total += tokens(ex3_skills[ex3_pick][1])
    print(ex3_req, "->", ex3_total, "tokens")
