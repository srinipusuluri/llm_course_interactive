"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 4: Features & labels with pandas | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S01_L04_features-and-labels-with-pandas_lab_starter.py
Needs: Python 3.10+ and pandas
"""
import pandas as pd


# ======================================================================
# Exercise 1: Houses: X and y
# Build a DataFrame of 5 houses with rooms, area and price. Put rooms
# and area in X and price in y, then print the shape of X and the shape
# of y.
# Expected output:
#   X: (5, 2) y: (5,)
# ======================================================================
print("--- Exercise 1 ---")
ex1_df = pd.DataFrame({
    "rooms": [2, 3, 3, 4, 5],
    "area":  [800, 1100, 1250, 1600, 2100],
    "price": [150, 210, 230, 300, 390],
})
# TODO: ex1_X = the rooms and area columns, ex1_y = the price column
# print("X:", ex1_X.shape, "y:", ex1_y.shape)


# ======================================================================
# Exercise 2: Look before you model
# Using the houses table from exercise 1, print the mean area rounded to
# 1 place and the largest number of rooms. Then print how many houses
# have each number of rooms, sorted by rooms.
# Expected output:
#   mean area: 1370.0
#   max rooms: 5
#   rooms counts: {2: 1, 3: 2, 4: 1, 5: 1}
# ======================================================================
print("--- Exercise 2 ---")
# TODO: print the mean of the area column, rounded to 1 place
# TODO: print the max of the rooms column
# TODO: print ex1_df["rooms"].value_counts().sort_index().to_dict()


# ======================================================================
# Exercise 3: Drop the label
# A fruit table has weight, sweetness and a fruit name. Make X by
# dropping the fruit column, print its column names, then turn the label
# into numbers: 1 for orange, 0 for apple.
# Expected output:
#   features: ['weight', 'sweetness']
#   labels: [0, 1, 0, 0, 1, 1, 0]
# ======================================================================
print("--- Exercise 3 ---")
ex3_df = pd.DataFrame({
    "weight":    [150, 170, 140, 130, 180, 160, 120],
    "sweetness": [7, 6, 8, 9, 5, 6, 9],
    "fruit": ["apple", "orange", "apple", "apple", "orange", "orange", "apple"],
})
# TODO: ex3_X = ex3_df without the fruit column; print list(ex3_X.columns)
# TODO: ex3_y = 1 where fruit is orange, else 0; print it as a list
