import numpy as np
from autograd.tensor import Tensor


class Linear:
    def forward(self, x):
        return x


class ReLU:
    def forward(self, x):
        out = Tensor(np.maximum(0, x.data), (x,), "relu")

        def _backward():
            x.grad += (x.data > 0) * out.grad

        out._backward = _backward
        return out


class Sigmoid:
    def forward(self, x):
        sig = 1 / (1 + np.exp(-x.data))
        out = Tensor(sig, (x,), "sigmoid")

        def _backward():
            x.grad += sig * (1 - sig) * out.grad

        out._backward = _backward
        return out


class Tanh:
    def forward(self, x):
        t = np.tanh(x.data)
        out = Tensor(t, (x,), "tanh")

        def _backward():
            x.grad += (1 - t**2) * out.grad # bentuk lain dari sech²(x)

        out._backward = _backward
        return out


class Softmax:
    def forward(self, x):
        exp = np.exp(x.data - np.max(x.data, axis=1, keepdims=True))
        s = exp / np.sum(exp, axis=1, keepdims=True)
        out = Tensor(s, (x,), "softmax")

        def _backward():

            for i in range(len(s)):

                si = s[i].reshape(-1,1)
                jacobian = np.diagflat(si) - si @ si.T

                x.grad[i] += jacobian @ out.grad[i]

        out._backward = _backward
        return out