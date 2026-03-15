from src.micrograd.node import Node
from src.micrograd.layers import Layer
from src.micrograd.losses import Loss
from src.micrograd.optimizers import Optimizer


class Sequential:
    def __init__(self):
        self.layers: list[Layer] = []
        self.loss_func: Loss | None = None
        self.optimizer: Optimizer | None = None

    def add(self, layer: Layer):
        self.layers.append(layer)

    def compile(self, loss: Loss, optimizer: Optimizer):
        self.loss_func = loss
        self.optimizer = optimizer

    def forward(self, x: list[Node]) -> list[Node]:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def parameters(self) -> list[Node]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def fit(self, X: list[list[float]], y: list[list[float]], epochs: int = 100):
        if self.loss_func is None or self.optimizer is None:
            raise ValueError("Compile dulu bos")

        for epoch in range(epochs):
            total_loss = Node(0.0)

            for x_sample, y_sample in zip(X, y):
                x_nodes = [Node(v) for v in x_sample]
                y_nodes = [Node(v) for v in y_sample]

                y_pred = self.forward(x_nodes)
                loss = self.loss_func.forward(y_pred, y_nodes)
                total_loss = total_loss + loss

            avg_loss = total_loss / len(X)

            self.optimizer.zero_grad(self)
            avg_loss.backward()
            self.optimizer.step(self)

            if epoch % 10 == 0:
                print(f"Epoch {epoch} | Loss: {avg_loss.value:.4f}")