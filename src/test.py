import numpy as np
from losses.losses import BinaryCrossEntropy
from nn.activations import ReLU, Sigmoid
from nn.layers import Dense
from nn.model import FFNN

model = FFNN()

model.add(Dense(8,16))
model.add(ReLU())
model.add(Dense(16,1))
model.add(Sigmoid())

loss = BinaryCrossEntropy()

# opt = GradientDescent(model.parameters(), lr=0.01)

# train(model, X_train, y_train, loss, opt, epochs=100)