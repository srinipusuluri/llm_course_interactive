# Lab for Lecture 4: Features & labels with pandas

Section 1: Machine Learning  ·  ML, Deep Learning & LLMs: Zero to Practice

Files: `S01_L04_features-and-labels-with-pandas_lab_starter.py` (fill in the TODOs) and `S01_L04_features-and-labels-with-pandas_lab_solution.py` (check your work).

Run a file with `python <file>.py` (Python 3.10 or newer). Needs: Python 3.10+ and pandas (`pip install numpy scikit-learn pandas` covers every lab in this course). No install? Paste the code into Google Colab, or into the ML · Deep Learning · LLM classroom, and press Run.

Both lab files start with these imports:

```python
import pandas as pd
```

## Exercise 1: Houses: X and y

Build a DataFrame of 5 houses with rooms, area and price. Put rooms and area in X and price in y, then print the shape of X and the shape of y.

**Starter code**

```python
ex1_df = pd.DataFrame({
    "rooms": [2, 3, 3, 4, 5],
    "area":  [800, 1100, 1250, 1600, 2100],
    "price": [150, 210, 230, 300, 390],
})
# TODO: ex1_X = the rooms and area columns, ex1_y = the price column
# print("X:", ex1_X.shape, "y:", ex1_y.shape)
```

**Expected output**

```text
X: (5, 2) y: (5,)
```

## Exercise 2: Look before you model

Using the houses table from exercise 1, print the mean area rounded to 1 place and the largest number of rooms. Then print how many houses have each number of rooms, sorted by rooms.

**Starter code**

```python
# TODO: print the mean of the area column, rounded to 1 place
# TODO: print the max of the rooms column
# TODO: print ex1_df["rooms"].value_counts().sort_index().to_dict()
```

**Expected output**

```text
mean area: 1370.0
max rooms: 5
rooms counts: {2: 1, 3: 2, 4: 1, 5: 1}
```

## Exercise 3: Drop the label

A fruit table has weight, sweetness and a fruit name. Make X by dropping the fruit column, print its column names, then turn the label into numbers: 1 for orange, 0 for apple.

**Starter code**

```python
ex3_df = pd.DataFrame({
    "weight":    [150, 170, 140, 130, 180, 160, 120],
    "sweetness": [7, 6, 8, 9, 5, 6, 9],
    "fruit": ["apple", "orange", "apple", "apple", "orange", "orange", "apple"],
})
# TODO: ex3_X = ex3_df without the fruit column; print list(ex3_X.columns)
# TODO: ex3_y = 1 where fruit is orange, else 0; print it as a list
```

**Expected output**

```text
features: ['weight', 'sweetness']
labels: [0, 1, 0, 0, 1, 1, 0]
```

---

## Solutions

### Exercise 1: Houses: X and y

```python
ex1_df = pd.DataFrame({
    "rooms": [2, 3, 3, 4, 5],
    "area":  [800, 1100, 1250, 1600, 2100],
    "price": [150, 210, 230, 300, 390],
})
ex1_X = ex1_df[["rooms", "area"]]
ex1_y = ex1_df["price"]
print("X:", ex1_X.shape, "y:", ex1_y.shape)
```

### Exercise 2: Look before you model

```python
print("mean area:", round(float(ex1_df["area"].mean()), 1))
print("max rooms:", int(ex1_df["rooms"].max()))
print("rooms counts:", ex1_df["rooms"].value_counts().sort_index().to_dict())
```

### Exercise 3: Drop the label

```python
ex3_df = pd.DataFrame({
    "weight":    [150, 170, 140, 130, 180, 160, 120],
    "sweetness": [7, 6, 8, 9, 5, 6, 9],
    "fruit": ["apple", "orange", "apple", "apple", "orange", "orange", "apple"],
})
ex3_X = ex3_df.drop(columns="fruit")
print("features:", list(ex3_X.columns))
ex3_y = (ex3_df["fruit"] == "orange").astype(int)
print("labels:", ex3_y.tolist())
```
