from src.micrograd.node import Node

class Loss:
    def forward(self, y_pred, y_true):
        raise NotImplementedError

class MeanSquaredError(Loss):
    def forward(self, y_pred: list, y_true: list) -> Node:
        n = len(y_pred)
        mse = sum((y_pred[i] - y_true[i]) ** 2 for i in range(n)) / n
        return mse