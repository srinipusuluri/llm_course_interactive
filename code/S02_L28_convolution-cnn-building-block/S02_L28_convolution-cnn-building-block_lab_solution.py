"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 28: Convolution (CNN building block) | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S02_L28_convolution-cnn-building-block_lab_solution.py
Needs: Python 3.10+ and numpy
"""
import numpy as np


# ======================================================================
# Exercise 1: One patch by hand
# A 3 by 3 image patch and a 3 by 3 kernel are given. Multiply them
# element by element and add everything up, exactly what a convolution
# does at one position. Print the response.
# Expected output:
#   response: 3.0
# ======================================================================
print("--- Exercise 1 ---")
ex1_patch = np.array([[1, 2, 0], [0, 1, 3], [2, 2, 1]], dtype=float)
ex1_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
print("response:", float(np.sum(ex1_patch * ex1_kernel)))


# ======================================================================
# Exercise 2: A horizontal edge
# Write conv2d, taking an image and a kernel, with the lesson's two
# loops and no padding. The image has two dark rows above three bright
# rows. Use a kernel with minus ones on top and ones at the bottom, and
# print the output.
# Expected output:
#   [[15. 15. 15.]
#    [15. 15. 15.]
#    [ 0.  0.  0.]]
# ======================================================================
print("--- Exercise 2 ---")
def conv2d(img, kernel):
    h, w = img.shape; k = kernel.shape[0]
    out = np.zeros((h - k + 1, w - k + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(img[i:i+k, j:j+k] * kernel)
    return out

ex2_img = np.array([[0] * 5] * 2 + [[5] * 5] * 3, dtype=float)
ex2_kernel = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=float)
print(conv2d(ex2_img, ex2_kernel))


# ======================================================================
# Exercise 3: Bright to dark
# Now the image is bright on the left, value 8, and dark on the right.
# Run the lesson's vertical edge kernel with your conv2d. Print the
# output shape, the first row, and the edge strength, the largest
# absolute value.
# Expected output:
#   output shape: (3, 4)
#   first row   : [  0. -24. -24.   0.]
#   edge strength: 24.0
# ======================================================================
print("--- Exercise 3 ---")
ex3_img = np.array([[8, 8, 8, 0, 0, 0]] * 5, dtype=float)
ex3_vertical = np.array([[-1, 0, 1]] * 3, dtype=float)
ex3_out = conv2d(ex3_img, ex3_vertical)
print("output shape:", ex3_out.shape)
print("first row   :", ex3_out[0])
print("edge strength:", float(np.abs(ex3_out).max()))
