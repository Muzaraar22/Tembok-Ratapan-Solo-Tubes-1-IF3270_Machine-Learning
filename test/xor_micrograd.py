from src.micrograd.node import Node
from src.micrograd.models import Sequential
from src.micrograd.layers import Dense
from src.micrograd.activations import Tanh, Sigmoid
from src.micrograd.losses import MeanSquaredError
from src.micrograd.optimizers import SGD

X = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]
y = [
    [0],
    [1],
    [1],
    [0]
]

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
for i in range(len(X)):
    x_nodes = [Node(v) for v in X[i]]
    pred = model.forward(x_nodes)
    pred_val = pred[0].value
    target_val = y[i][0]
    print(f"Input: {X[i]} | Target: {target_val} | Prediction: {pred_val:.4f}")