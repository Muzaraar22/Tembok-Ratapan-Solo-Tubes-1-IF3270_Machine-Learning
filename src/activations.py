import numpy as np
        
class Linear: # f(x) = x
    def forward(self, x: np.ndarray) -> np.ndarray:
        return x
    def backward(self, x: np.ndarray) -> np.ndarray:
        return np.ones_like(x)

class ReLU: # f(x) = max(0, x)
    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    def backward(self, x: np.ndarray) -> np.ndarray:
        return np.where(x > 0, 1, 0)
    
class Sigmoid:
    def forward(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))
    def backward(self, x: np.ndarray) -> np.ndarray:
        return x * (1 - x)
    
class Tanh:
    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)
    def backward(self, x: np.ndarray) -> np.ndarray:
        sech = 2 / (np.exp(x) + np.exp(-x))
        return sech**2 # ini sbnrnya bisa pake 1-tanh(x)**2 (dari self forward bisa)


