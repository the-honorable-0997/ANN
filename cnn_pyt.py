import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# -----------------------------
# STEP 1 : Load Dataset
# -----------------------------

transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

# -----------------------------
# STEP 2 : CNN Model
# -----------------------------

class CNN(nn.Module):

    def __init__(self):

        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(
            1,
            32,
            kernel_size=3
        )

        self.pool = nn.MaxPool2d(2,2)

        self.fc1 = nn.Linear(32*13*13, 128)

        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):

        x = torch.relu(self.conv1(x))

        x = self.pool(x)

        x = x.view(-1, 32*13*13)

        x = torch.relu(self.fc1(x))

        x = self.fc2(x)

        return x

# -----------------------------
# STEP 3 : Create Model
# -----------------------------

model = CNN()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# -----------------------------
# STEP 4 : Training
# -----------------------------

epochs = 5

for epoch in range(epochs):

    for images, labels in train_loader:

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    print(f"Epoch {epoch+1} completed")

# -----------------------------
# STEP 5 : Testing
# -----------------------------

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("\nAccuracy :", accuracy)