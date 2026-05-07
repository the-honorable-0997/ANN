import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

# -----------------------------
# STEP 1 : Load Dataset
# -----------------------------

iris = load_iris()

X = iris.data
Y = iris.target.reshape(-1,1)

# -----------------------------
# STEP 2 : One Hot Encoding
# -----------------------------

encoder = OneHotEncoder(sparse_output=False)

Y = encoder.fit_transform(Y)

# -----------------------------
# STEP 3 : Train Test Split
# -----------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 4 : Feature Scaling
# -----------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# STEP 5 : Network Architecture
# -----------------------------

input_neurons = 4
hidden_neurons = 100
output_neurons = 3

# random weights
np.random.seed(1)

w1 = np.random.randn(input_neurons, hidden_neurons)
b1 = np.zeros((1, hidden_neurons))

w2 = np.random.randn(hidden_neurons, output_neurons)
b2 = np.zeros((1, output_neurons))

lr = 0.001
epochs = 1000

# -----------------------------
# STEP 6 : Activation Functions
# -----------------------------

# ReLU
def relu(x):
    return np.maximum(0, x)

# derivative of ReLU
def relu_derivative(x):
    return np.where(x > 0, 1, 0)

# Softmax
def softmax(x):
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp / np.sum(exp, axis=1, keepdims=True)

# -----------------------------
# STEP 7 : Training
# -----------------------------

for epoch in range(epochs):

    # -------------------------
    # FORWARD PROPAGATION
    # -------------------------

    z1 = np.dot(X_train, w1) + b1
    a1 = relu(z1)

    z2 = np.dot(a1, w2) + b2
    output = softmax(z2)

    # -------------------------
    # ERROR
    # -------------------------

    error = output - Y_train

    # -------------------------
    # BACKPROPAGATION
    # -------------------------

    dw2 = np.dot(a1.T, error)
    db2 = np.sum(error, axis=0, keepdims=True)

    hidden_error = np.dot(error, w2.T) * relu_derivative(z1)

    dw1 = np.dot(X_train.T, hidden_error)
    db1 = np.sum(hidden_error, axis=0, keepdims=True)

    # -------------------------
    # UPDATE WEIGHTS
    # -------------------------

    w2 -= lr * dw2
    b2 -= lr * db2

    w1 -= lr * dw1
    b1 -= lr * db1

# -----------------------------
# STEP 8 : Testing
# -----------------------------

z1 = np.dot(X_test, w1) + b1
a1 = relu(z1)

z2 = np.dot(a1, w2) + b2
predictions = softmax(z2)

predicted_classes = np.argmax(predictions, axis=1)
actual_classes = np.argmax(Y_test, axis=1)

# -----------------------------
# STEP 9 : Accuracy
# -----------------------------

accuracy = np.mean(predicted_classes == actual_classes)

print("Accuracy :", accuracy * 100)