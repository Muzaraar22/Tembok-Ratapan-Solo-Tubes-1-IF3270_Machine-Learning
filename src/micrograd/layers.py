import random
import math
from src.micrograd.node import Node


class Layer:
    def __init__(self):
        self.x = None

    def forward(self, x: list[Node]) -> list[Node]:
        raise NotImplementedError

    def parameters(self) -> list[Node]:
        return []


class Dense(Layer):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()

        self.W = [
            [Node(random.uniform(input_size, output_size)) * 0.01 for _ in range(output_size)]
            for _ in range(input_size)
        ]
        self.b = [Node(0.0) for _ in range(output_size)]

    def forward(self, x: list[Node]) -> list[Node]:
        self.x = x
        out = []

        for j in range(len(self.b)):
            activation = sum(
                (x[i] * self.W[i][j] for i in range(len(x))),
                self.b[j]
            )
            out.append(activation)

        return out

    def parameters(self) -> list[Node]:
        params = []

        for row in self.W:
            params.extend(row)
        params.extend(self.b)
        
        return params