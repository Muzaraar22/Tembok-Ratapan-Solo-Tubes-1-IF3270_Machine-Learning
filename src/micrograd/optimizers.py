class Optimizer:
    def zero_grad(self, model):
        raise NotImplementedError

    def step(self, model):
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate
        
    def zero_grad(self, model):
        for p in model.parameters():
            p.grad = 0.0
            
    def step(self, model):
        for p in model.parameters():
            p.value -= self.learning_rate * p.grad