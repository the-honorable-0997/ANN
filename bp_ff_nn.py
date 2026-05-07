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

# OR gate output
Y = np.array([
    [0],
    [1],
    [1],
    [1]
])

# -----------------------------
# STEP 2 : Initialize Weights
# -----------------------------

np.random.seed(1)

# input -> hidden layer
w1 = np.random.rand(2,3)

# hidden -> output layer
w2 = np.random.rand(3,1)

# biases
b1 = np.random.rand(1,3)
b2 = np.random.rand(1,1)

lr = 0.1

# -----------------------------
# STEP 3 : Activation Function
# -----------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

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

    # hidden layer
    hidden_input = np.dot(X, w1) + b1
    hidden_output = sigmoid(hidden_input)

    # output layer
    final_input = np.dot(hidden_output, w2) + b2
    predicted_output = sigmoid(final_input)

    # -------------------------
    # ERROR
    # -------------------------

    error = Y - predicted_output

    # -------------------------
    # BACKPROPAGATION
    # -------------------------

    d_output = error * sigmoid_derivative(predicted_output)

    hidden_error = d_output.dot(w2.T)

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