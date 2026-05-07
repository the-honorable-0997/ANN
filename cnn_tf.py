import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.datasets import mnist

# -----------------------------
# STEP 1 : Load Dataset
# -----------------------------

(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

# -----------------------------
# STEP 2 : Normalize Data
# -----------------------------

X_train = X_train / 255.0
X_test = X_test / 255.0

# reshape for CNN
X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)

# -----------------------------
# STEP 3 : Build CNN
# -----------------------------

model = Sequential()

# convolution layer
model.add(
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(28,28,1)
    )
)

# pooling layer
model.add(MaxPooling2D((2,2)))

# flatten layer
model.add(Flatten())

# dense hidden layer
model.add(Dense(128, activation='relu'))

# output layer
model.add(Dense(10, activation='softmax'))

# -----------------------------
# STEP 4 : Compile Model
# -----------------------------

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# STEP 5 : Train Model
# -----------------------------

model.fit(
    X_train,
    Y_train,
    epochs=5
)

# -----------------------------
# STEP 6 : Evaluate
# -----------------------------

loss, accuracy = model.evaluate(X_test, Y_test)

print("\nAccuracy :", accuracy * 100)