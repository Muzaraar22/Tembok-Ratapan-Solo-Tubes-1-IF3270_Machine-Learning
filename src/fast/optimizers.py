import numpy as np

class Optimizer:
    def step(self, model):
        raise NotImplementedError

    def get_config(self):
        return {
            "name": self.__class__.__name__,
        }

class SGD(Optimizer):
    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def get_config(self):
        return {
            "name": "SGD",
            "learning_rate": self.learning_rate,
        }
        
    def step(self, model):
        for layer in model.layers:
            if getattr(layer, 'trainable', False):
                layer.W -= self.learning_rate * layer.dW
                layer.b -= self.learning_rate * layer.db


class AdamW(Optimizer):
    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not (0.0 <= beta1 < 1.0):
            raise ValueError("beta1 must be in [0, 1)")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError("beta2 must be in [0, 1)")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")

        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        self._m = {}
        self._v = {}
        self._t = 0

    def get_config(self):
        return {
            "name": "AdamW",
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
        }

    def _state_key(self, layer, param_name):
        return (id(layer), param_name)

    def _init_state_if_needed(self, key, param):
        if key not in self._m:
            self._m[key] = np.zeros_like(param)
            self._v[key] = np.zeros_like(param)

    def _update_param(self, layer, param_name, param, grad):
        key = self._state_key(layer, param_name)
        self._init_state_if_needed(key, param)

        m = self._m[key]
        v = self._v[key]

        m[:] = self.beta1 * m + (1.0 - self.beta1) * grad
        v[:] = self.beta2 * v + (1.0 - self.beta2) * (grad * grad)

        m_hat = m / (1.0 - self.beta1 ** self._t)
        v_hat = v / (1.0 - self.beta2 ** self._t)

        param -= self.learning_rate * (
            m_hat / (np.sqrt(v_hat) + self.eps)
            + self.weight_decay * param
        )

    def step(self, model):
        self._t += 1
        for layer in model.layers:
            if not getattr(layer, "trainable", False):
                continue
            self._update_param(layer, "W", layer.W, layer.dW)
            self._update_param(layer, "b", layer.b, layer.db)