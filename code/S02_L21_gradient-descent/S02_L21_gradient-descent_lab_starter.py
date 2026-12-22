"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 21: Gradient descent | Lab STARTER

Complete each exercise below, then run this file and compare with the expected output.
Run:  python S02_L21_gradient-descent_lab_starter.py
Needs: Python 3.10+ (standard library only)
"""

# ======================================================================
# Exercise 1: One step by hand
# The loss is w minus 5, squared, so the gradient is 2 times w minus 5.
# Start at w of 1 with a learning rate of 0.25. Compute the gradient,
# take one update step, and print both.
# Expected output:
#   gradient: -8.0
#   new w: 3.0
# ======================================================================
print("--- Exercise 1 ---")
ex1_w = 1.0
ex1_lr = 0.25
# TODO: ex1_grad = 2 * (ex1_w - 5)
# TODO: update ex1_w with the gradient-descent rule
# print("gradient:", ex1_grad)
# print("new w:", ex1_w)


# ======================================================================
# Exercise 2: Walk down to -2
# Now the loss is w plus 2, squared, with gradient 2 times w plus 2.
# Start at w of 4, use a learning rate of 0.1 and take 30 steps in a
# loop. Print w rounded to 4 places.
# Expected output:
#   w after 30 steps: -1.9926
# ======================================================================
print("--- Exercise 2 ---")
ex2_w = 4.0
for ex2_step in range(30):
    # TODO: ex2_w = ex2_w - 0.1 * (2 * (ex2_w + 2))
    pass
print("w after 30 steps:", round(ex2_w, 4))


# ======================================================================
# Exercise 3: Compare learning rates
# Write descend, taking a learning rate, that runs 20 steps on the
# lesson's loss, w minus 3 squared, from w of 0 and returns w. Print w
# and the loss for learning rates 0.01, 0.1 and 1.1.
# Expected output:
#   lr=0.01: w=0.997  loss=4.011
#   lr=0.1: w=2.965  loss=0.001
#   lr=1.1: w=-112.013  loss=13227.944
# ======================================================================
print("--- Exercise 3 ---")
def descend(lr, steps=20, w=0.0):
    # TODO: repeat steps times: w = w - lr * 2 * (w - 3)
    return w

for ex3_lr in (0.01, 0.1, 1.1):
    ex3_w = descend(ex3_lr)
    # print(f"lr={ex3_lr}: w={ex3_w:.3f}  loss={(ex3_w - 3) ** 2:.3f}")
