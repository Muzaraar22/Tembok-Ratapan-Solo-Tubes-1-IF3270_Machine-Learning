# ganti ke Adam nanti

class Optimizer:
    def step(self, model):
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate
        
    def step(self, model):
        for layer in model.layers:
            if getattr(layer, 'trainable', False):
                layer.W -= self.learning_rate * layer.dW
                layer.b -= self.learning_rate * layer.db