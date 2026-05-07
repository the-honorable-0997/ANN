import numpy as np

# -----------------------------
# STEP 1 : Define 4 Patterns
# -----------------------------

p1 = np.array([1, -1, 1, -1])
p2 = np.array([-1, 1, -1, 1])
p3 = np.array([1, 1, -1, -1])
p4 = np.array([-1, -1, 1, 1])

patterns = [p1, p2, p3, p4]

# -----------------------------
# STEP 2 : Initialize Weight Matrix
# -----------------------------

n = len(p1)

W = np.zeros((n, n))

# -----------------------------
# STEP 3 : Train Network
# -----------------------------

for p in patterns:

    # outer product
    W += np.outer(p, p)

# remove self-connections
np.fill_diagonal(W, 0)

print("Weight Matrix:\n")
print(W)

# -----------------------------
# STEP 4 : Test Pattern
# -----------------------------

test = np.array([1, -1, 1, -1])

print("\nInput Pattern:")
print(test)

# -----------------------------
# STEP 5 : Recall Process
# -----------------------------

result = np.dot(W, test)

# activation function
output = np.where(result >= 0, 1, -1)

print("\nRecalled Pattern:")
print(output)