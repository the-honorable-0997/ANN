import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np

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
# STEP 4 : Build Model
# -----------------------------

model = Sequential()

# Logistic regression layer
model.add(Dense(
    3,
    activation='softmax',
    input_shape=(4,)
))

# -----------------------------
# STEP 5 : Compile Model
# -----------------------------

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# STEP 6 : Train Model
# -----------------------------

model.fit(
    X_train,
    Y_train,
    epochs=100,
    verbose=1
)

# -----------------------------
# STEP 7 : Prediction
# -----------------------------

predictions = model.predict(X_test)

predicted_classes = np.argmax(predictions, axis=1)

# -----------------------------
# STEP 8 : Evaluation
# -----------------------------

accuracy = accuracy_score(Y_test, predicted_classes)

print("\nAccuracy :", accuracy * 100)