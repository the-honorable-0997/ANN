import numpy as np

# -----------------------------
# STEP 1 : Input Dataset
# -----------------------------

X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])

# XOR outputs
Y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# -----------------------------
# STEP 2 : Initialize Weights
# -----------------------------

np.random.seed(1)

# input -> hidden
w1 = np.random.rand(2,2)

# hidden bias
b1 = np.random.rand(1,2)

# hidden -> output
w2 = np.random.rand(2,1)

# output bias
b2 = np.random.rand(1,1)

lr = 0.1

# -----------------------------
# STEP 3 : Activation Function
# -----------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# derivative for backprop
def sigmoid_derivative(x):
    return x * (1 - x)

# -----------------------------
# STEP 4 : Training
# -----------------------------

epochs = 10000

for epoch in range(epochs):

    # -------------------------
    # FORWARD PROPAGATION
    # -------------------------

    # hidden layer input
    hidden_input = np.dot(X, w1) + b1

    # hidden layer output
    hidden_output = sigmoid(hidden_input)

    # output layer input
    final_input = np.dot(hidden_output, w2) + b2

    # predicted output
    predicted_output = sigmoid(final_input)

    # -------------------------
    # ERROR CALCULATION
    # -------------------------

    error = Y - predicted_output

    # -------------------------
    # BACKPROPAGATION
    # -------------------------

    # output layer gradient
    d_output = error * sigmoid_derivative(predicted_output)

    # hidden layer error
    hidden_error = d_output.dot(w2.T)

    # hidden layer gradient
    d_hidden = hidden_error * sigmoid_derivative(hidden_output)

    # -------------------------
    # UPDATE WEIGHTS
    # -------------------------

    w2 += hidden_output.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr

    w1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

# -----------------------------
# STEP 5 : Final Output
# -----------------------------

print("\nPredicted Output:\n")

print(predicted_output)