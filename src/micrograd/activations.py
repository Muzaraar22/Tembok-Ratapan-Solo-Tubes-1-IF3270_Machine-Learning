from src.micrograd.node import Node
from src.micrograd.layers import Layer
from src.micrograd.functions import exp, relu, sigmoid, tanh

class Linear(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: list[Node]) -> list[Node]:
        return x
        
    def parameters(self) -> list[Node]:
        return []


class ReLU(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: list[Node]) -> list[Node]:
        return [relu(node) for node in x] 
        
    def parameters(self) -> list[Node]:
        return []


class Sigmoid(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: list[Node]) -> list[Node]:
        return [sigmoid(node) for node in x]
        
    def parameters(self) -> list[Node]:
        return []

class Tanh(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: list[Node]) -> list[Node]:
        return [tanh(node) for node in x]
        
    def parameters(self) -> list[Node]:
        return []
    
class Softmax(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, x: list[Node]) -> list[Node]:
        max_val = max([node.value for node in x])
        exp_x = [exp(node - max_val) for node in x]
        sum_exp_x = sum(exp_x)
        
        return [node / sum_exp_x for node in exp_x]
        
    def parameters(self) -> list[Node]:
        return []