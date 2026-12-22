"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 49: LangGraph: state, nodes & conditional edges | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S04_L49_langgraph-state-nodes-and-conditional-edges_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""

# ======================================================================
# Exercise 1: Merge a partial update
# Write apply_update, which returns a new state with the node's update
# merged in, without changing the old state. Run the count up node once
# and print the new state and the old one.
# Expected output:
#   new: {'count': 1, 'log': 'start'}
#   old: {'count': 0, 'log': 'start'}
# ======================================================================
print("--- Exercise 1 ---")
def count_up(state):
    return {"count": state["count"] + 1}

def apply_update(state, update):
    # TODO: return a NEW dict: the old state with the update merged in
    return state

ex1_old = {"count": 0, "log": "start"}
ex1_new = apply_update(ex1_old, count_up(ex1_old))
print("new:", ex1_new)
print("old:", ex1_old)


# ======================================================================
# Exercise 2: A router function
# Write a router that returns retry when the score is below 0.8 and
# fewer than 3 attempts were made, and finish otherwise. Use the mapping
# to print the next node for the three test states.
# Expected output:
#   {'score': 0.5, 'attempts': 1} -> generate
#   {'score': 0.9, 'attempts': 1} -> END
#   {'score': 0.6, 'attempts': 3} -> END
# ======================================================================
print("--- Exercise 2 ---")
def ex2_router(state):
    # TODO: return "retry" if score < 0.8 and attempts < 3, else "finish"
    return "finish"

ex2_mapping = {"retry": "generate", "finish": "END"}
ex2_states = [{"score": 0.5, "attempts": 1},
              {"score": 0.9, "attempts": 1},
              {"score": 0.6, "attempts": 3}]
for ex2_state in ex2_states:
    print(ex2_state, "->", ex2_mapping[ex2_router(ex2_state)])


# ======================================================================
# Exercise 3: Run a tiny graph
# Finish run_graph: start at the node after START, run each node and
# merge its update, print the node and the guess, then follow the router
# or the normal edge until END. The guess grows by 7 until it is within
# 5 of 30.
# Expected output:
#   guess -> 7
#   check -> 7
#   guess -> 14
#   check -> 14
#   guess -> 21
#   check -> 21
#   guess -> 28
#   check -> 28
#   final: 28 after 4 tries
# ======================================================================
print("--- Exercise 3 ---")
def guess(s): return {"guess": s["guess"] + 7, "tries": s["tries"] + 1}
def check(s): return {"close": abs(s["target"] - s["guess"]) <= 5}
def ex3_route(s): return "done" if s["close"] else "again"

def run_graph(nodes, edges, routers, state):
    # TODO: node = edges["START"]; loop while node != "END":
    #   merge nodes[node](state) into state with apply_update,
    #   print(node, "->", state["guess"]),
    #   then use routers[node] if there is one, else edges[node]
    return state

ex3_nodes = {"guess": guess, "check": check}
ex3_edges = {"START": "guess", "guess": "check"}
ex3_routers = {"check": (ex3_route, {"again": "guess", "done": "END"})}
ex3_start = {"guess": 0, "target": 30, "tries": 0, "close": False}
ex3_final = run_graph(ex3_nodes, ex3_edges, ex3_routers, ex3_start)
print("final:", ex3_final["guess"], "after", ex3_final["tries"], "tries")
