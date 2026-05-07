import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# STEP 1 : Training Data
# -----------------------------

# AND gate inputs
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Expected outputs
Y = np.array([0, 0, 0, 1])

# -----------------------------
# STEP 2 : Initialize weights
# -----------------------------

w = np.zeros(2)     # two weights
b = 0               # bias
lr = 0.1            # learning rate

# -----------------------------
# STEP 3 : Activation Function
# -----------------------------

def activation(net):
    if net >= 0:
        return 1
    else:
        return 0

# -----------------------------
# STEP 4 : Training
# -----------------------------

epochs = 10

for epoch in range(epochs):

    print(f"\nEpoch {epoch+1}")

    for i in range(len(X)):

        # weighted sum
        net = np.dot(w, X[i]) + b

        # predicted output
        output = activation(net)

        # error calculation
        error = Y[i] - output

        # perceptron learning law
        w = w + lr * error * X[i]
        b = b + lr * error

        print("Input:", X[i],
              "Target:", Y[i],
              "Output:", output,
              "Error:", error)

# -----------------------------
# STEP 5 : Final weights
# -----------------------------

print("\nFinal Weights:", w)
print("Final Bias:", b)

# -----------------------------
# STEP 6 : Plot points
# -----------------------------

for i in range(len(X)):

    if Y[i] == 0:
        plt.scatter(X[i][0], X[i][1], color='red', marker='o')
    else:
        plt.scatter(X[i][0], X[i][1], color='blue', marker='s')

# -----------------------------
# STEP 7 : Decision Boundary
# -----------------------------

x_values = np.linspace(-0.5, 1.5, 100)

if w[1] != 0:
    y_values = -(w[0] * x_values + b) / w[1]
    plt.plot(x_values, y_values)

# -----------------------------
# STEP 8 : Graph labels
# -----------------------------

plt.title("Perceptron Decision Region")
plt.xlabel("X1")
plt.ylabel("X2")
plt.grid(True)

plt.show()