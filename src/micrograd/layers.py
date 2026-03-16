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
    def __init__(
        self,
        input_size: int,
        output_size: int,
        init: str = "uniform",
        seed: int | None = None,
        uniform_lower: float = -1.0,
        uniform_upper: float = 1.0,
        normal_mean: float = 0.0,
        normal_variance: float = 1.0,
    ):
        super().__init__()

        if uniform_lower > uniform_upper:
            raise ValueError("masa uniform_lower lebih besar dari uniform_upper, mikir kids")

        if normal_variance < 0:
            raise ValueError("variance tidak boleh negatif, mikir kids")

        rng = random.Random(seed)

        self.W = [
            [
                Node(
                    self._initialize_value(
                        rng=rng,
                        init=init,
                        uniform_lower=uniform_lower,
                        uniform_upper=uniform_upper,
                        normal_mean=normal_mean,
                        normal_variance=normal_variance,
                    )
                )
                for _ in range(output_size)
            ]
            for _ in range(input_size)
        ]
        self.b = [
            Node(
                self._initialize_value(
                    rng=rng,
                    init=init,
                    uniform_lower=uniform_lower,
                    uniform_upper=uniform_upper,
                    normal_mean=normal_mean,
                    normal_variance=normal_variance,
                )
            )
            for _ in range(output_size)
        ]

    def _initialize_value(
        self,
        rng: random.Random,
        init: str,
        uniform_lower: float,
        uniform_upper: float,
        normal_mean: float,
        normal_variance: float,
    ) -> float:
        if init == "zero":
            return 0.0

        if init == "uniform":
            return rng.uniform(uniform_lower, uniform_upper)

        if init == "normal":
            return rng.gauss(normal_mean, math.sqrt(normal_variance))

        raise ValueError(f"Unsupported initialization method: {init}")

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