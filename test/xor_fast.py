import numpy as np

from src.fast.models import Sequential
from src.fast.layers import Dense
from src.fast.activations import Tanh, Sigmoid
from src.fast.losses import MeanSquaredError
from src.fast.optimizers import SGD

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y = np.array([
    [0],
    [1],
    [1],
    [0]
])

model = Sequential()
model.add(Dense(input_size=2, output_size=4))
model.add(Tanh())
model.add(Dense(input_size=4, output_size=1))
model.add(Sigmoid())

loss_func = MeanSquaredError()
optimizer = SGD(learning_rate=0.1)
model.compile(loss=loss_func, optimizer=optimizer)

print("Start training")
model.fit(X, y, epochs=5000)

print("Result")
predictions = model.forward(X)

for i in range(len(X)):
    pred_val = predictions[i][0]
    target_val = y[i][0]
    print(f"Input: {X[i]} | Target: {target_val} | Prediction: {pred_val:.4f}")