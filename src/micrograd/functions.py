import math
from src.micrograd.node import Node

def relu(x: Node) -> Node:
    out_value = x.value if x.value > 0 else 0.0
    
    out = Node(out_value, (x,), op='ReLU')
    
    def _backward():
        x.grad += (1.0 if out.value > 0 else 0.0) * out.grad
        
    out._backward = _backward
    return out

def exp(x: Node) -> Node:
    out_value = math.exp(x.value)
    out = Node(out_value, (x,), op='exp')

    def _backward():
        x.grad += out.value * out.grad
        
    out._backward = _backward
    return out

def sigmoid(x: Node) -> Node:
    out_value = 1.0 / (1.0 + math.exp(-x.value))
    out = Node(out_value, (x,), op='sigmoid')

    def _backward():
        x.grad += (out.value * (1.0 - out.value)) * out.grad
        
    out._backward = _backward
    return out

def tanh(x: Node) -> Node:
    exp_2x = math.exp(2 * x.value)
    out_value = (exp_2x - 1.0) / (exp_2x + 1.0)
    
    out = Node(out_value, (x,), op='tanh')

    def _backward():
        x.grad += (1.0 - out.value**2) * out.grad
        
    out._backward = _backward
    return out