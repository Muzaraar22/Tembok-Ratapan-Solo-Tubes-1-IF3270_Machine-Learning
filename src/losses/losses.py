import numpy as np
from autograd.tensor import Tensor


class MSE:
    def __call__(self, y_pred, y_true):
        n = y_true.shape[0]
        diff = y_pred.data - y_true
        loss = np.sum(diff**2) / n
        out = Tensor(loss, (y_pred,), "mse")

        def _backward():
            y_pred.grad += 2 * (y_pred.data - y_true) / n

        out._backward = _backward
        return out


class BinaryCrossEntropy:
    def __call__(self, y_pred, y_true):
        eps = 1e-9 # buat cegah log(0)
        loss = -np.mean(
            y_true*np.log(y_pred.data+eps)
            +(1-y_true)*np.log(1-y_pred.data+eps)
        )

        out = Tensor(loss, (y_pred,), "bce")

        def _backward():
            y_pred.grad += (
                -(y_true/(y_pred.data+eps))
                +((1-y_true)/(1-y_pred.data+eps))
            ) / len(y_true)

        out._backward = _backward

        return out


class CategoricalCrossEntropy:
    def __call__(self, y_pred, y_true):
        eps = 1e-9
        loss = -np.mean(
            np.sum(y_true*np.log(y_pred.data+eps),axis=1)
        )

        out = Tensor(loss,(y_pred,), "cce")

        def _backward():
            y_pred.grad += -y_true/(y_pred.data+eps)/len(y_true)

        out._backward = _backward
        return out