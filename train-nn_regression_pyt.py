import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -----------------------------
# STEP 1 : Load Dataset
# -----------------------------

iris = load_iris()

X = iris.data
Y = iris.target

# -----------------------------
# STEP 2 : Train Test Split
# -----------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# STEP 3 : Feature Scaling
# -----------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# STEP 4 : Convert to Tensors
# -----------------------------

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

Y_train = torch.tensor(Y_train, dtype=torch.long)
Y_test = torch.tensor(Y_test, dtype=torch.long)

# -----------------------------
# STEP 5 : Create Neural Network
# -----------------------------

model = nn.Sequential(

    nn.Linear(4, 100),   # input -> hidden
    nn.ReLU(),

    nn.Linear(100, 3)    # hidden -> output
)

# -----------------------------
# STEP 6 : Loss and Optimizer
# -----------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)

# -----------------------------
# STEP 7 : Training
# -----------------------------

epochs = 100

for epoch in range(epochs):

    # forward propagation
    outputs = model(X_train)

    # calculate loss
    loss = criterion(outputs, Y_train)

    # clear old gradients
    optimizer.zero_grad()

    # backpropagation
    loss.backward()

    # update weights
    optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# -----------------------------
# STEP 8 : Testing
# -----------------------------

with torch.no_grad():

    outputs = model(X_test)

    _, predicted = torch.max(outputs, 1)

    accuracy = (predicted == Y_test).sum().item() / Y_test.size(0)

print("\nAccuracy :", accuracy * 100)