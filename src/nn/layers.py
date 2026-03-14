import numpy as np
from autograd.tensor import Tensor


class Dense:

    def __init__(self, in_features, out_features, init="uniform"):

        if init == "zero":
            W = np.zeros((in_features, out_features))

        elif init == "uniform":
            W = np.random.uniform(-1, 1, (in_features, out_features))

        elif init == "normal":
            W = np.random.normal(0, 1, (in_features, out_features))

        self.W = Tensor(W)
        self.b = Tensor(np.zeros((1, out_features)))


    def forward(self, x):
        return x @ self.W + self.b


    def parameters(self):
        return [self.W, self.b]