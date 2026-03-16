import numpy as np
from .layers import Layer

#btw di bawah ini sblm panggil forward, inputnya itu dari forward Dense (Net)
#backward di sini adalah dL/dNet Outputnya. dan derivative yang dimaksud itu dOut/dNet
class Linear(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x
    
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        derivative = np.ones_like(d_out)
        return derivative * d_out

class ReLU(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return np.maximum(0, x)
        
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        derivative = np.where(self.x > 0, 1.0, 0.0)
        return derivative * d_out

class Sigmoid(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_clip = np.clip(x, -500.0, 500.0)
        self.out = 1 / (1 + np.exp(-x_clip))
        return self.out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        derivative = self.out * (1 - self.out)
        return derivative * d_out

class Tanh(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.out = np.tanh(x)
        return self.out
        
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        derivative = 1.0 - self.out**2
        return derivative * d_out


class Softmax(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True)) # biar gak meledak
        self.out = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return self.out
        
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        sum_term = np.sum(self.out * d_out, axis=-1, keepdims=True)
        derivative = self.out * (d_out - sum_term)
        return derivative