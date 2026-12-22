"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 11: Decision tree | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S01_L11_decision-tree_lab_starter.py
Needs: Python 3.10+, numpy and scikit-learn
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text


# ======================================================================
# Exercise 1: A one-question tree
# Eight students: hours studied and whether they passed. Train a tree
# with max depth 1 and print its rule with export_text, naming the
# feature hours.
# Expected output:
#   |--- hours <= 5.00
#   |   |--- class: 0
#   |--- hours >  5.00
#   |   |--- class: 1
# ======================================================================
print("--- Exercise 1 ---")
ex1_X = np.array([[1], [2], [3], [4], [6], [7], [8], [9]], dtype=float)  # hours
ex1_y = np.array([0, 0, 0, 0, 1, 1, 1, 1])                               # 1 = passed
# TODO: ex1_tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(ex1_X, ex1_y)
# print(export_text(ex1_tree, feature_names=["hours"]).rstrip())


# ======================================================================
# Exercise 2: Two questions, then predict
# Eight customers with age and a member flag, 1 or 0, and whether they
# bought again. Train a tree with max depth 2, print its rules, then
# predict three new customers: age 30 non-member, age 55 non-member, age
# 24 member.
# Expected output:
#   |--- member <= 0.50
#   |   |--- age <= 45.00
#   |   |   |--- class: 0
#   |   |--- age >  45.00
#   |   |   |--- class: 1
#   |--- member >  0.50
#   |   |--- class: 1
#   predictions: [0, 1, 1]
# ======================================================================
print("--- Exercise 2 ---")
ex2_X = np.array([[22, 1], [25, 0], [35, 1], [40, 0], [45, 1], [50, 0], [28, 1], [60, 0]],
                 dtype=float)
ex2_y = np.array([1, 0, 1, 0, 1, 1, 1, 1])   # 1 = bought again
# TODO: train ex2_tree with max_depth=2 and random_state=0
# TODO: print its rules with feature_names=["age", "member"] (use .rstrip())
# TODO: print("predictions:", ex2_tree.predict([[30, 0], [55, 0], [24, 1]]).tolist())


# ======================================================================
# Exercise 3: Gini impurity by hand
# Write a gini function that takes the labels in a node and returns one
# minus the sum of each class share squared. Print it for a pure node
# and a fifty fifty node, then the size weighted Gini of a split into 4
# and 6 samples.
# Expected output:
#   pure node   : 0.0
#   50/50 node  : 0.5
#   split score : 0.317
# ======================================================================
print("--- Exercise 3 ---")
def gini(labels):
    # TODO: p = np.bincount(labels) / len(labels); return float(1 - np.sum(p ** 2))
    return 0.0

# TODO: print gini of [1, 1, 1, 1] and of [0, 0, 1, 1], rounded to 3 places
ex3_left, ex3_right = np.array([0, 0, 0, 1]), np.array([1, 1, 1, 1, 0, 1])
# TODO: ex3_w = (4 * gini(left) + 6 * gini(right)) / 10, print it rounded to 3
