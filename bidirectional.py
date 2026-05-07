import numpy as np

# -----------------------------
# STEP 1 : Define vector pairs
# -----------------------------

# Input vectors (bipolar form)
X1 = np.array([1, -1, 1])
X2 = np.array([-1, 1, -1])

# Output vectors
Y1 = np.array([1, -1])
Y2 = np.array([-1, 1])

# -----------------------------
# STEP 2 : Create weight matrix
# -----------------------------

# Outer products
W1 = np.outer(X1, Y1)
W2 = np.outer(X2, Y2)

# BAM weight matrix
W = W1 + W2

print("Weight Matrix:\n")
print(W)

# -----------------------------
# STEP 3 : Recall Y from X
# -----------------------------

print("\nRecall Y from X")

test_x = X1

yin = np.dot(test_x, W)

# Activation function
y = np.where(yin >= 0, 1, -1)

print("Input X :", test_x)
print("Recalled Y :", y)

# -----------------------------
# STEP 4 : Recall X from Y
# -----------------------------

print("\nRecall X from Y")

test_y = Y2

xin = np.dot(test_y, W.T)

x = np.where(xin >= 0, 1, -1)

print("Input Y :", test_y)
print("Recalled X :", x)