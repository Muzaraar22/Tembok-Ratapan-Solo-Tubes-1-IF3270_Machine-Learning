import numpy as np

class Sequential:
    def __init__(self):
        self.layers = []
        self.loss_func = None
        self.optimizer = None
        
    def add(self, layer):
        self.layers.append(layer)
        
    def compile(self, loss, optimizer):
        self.loss_func = loss
        self.optimizer = optimizer
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x
        
    def backward(self, d_loss: np.ndarray):
        for layer in reversed(self.layers):
            d_loss = layer.backward(d_loss)
            
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 100):
        if self.loss_func is None or self.optimizer is None:
            raise ValueError("Compile dulu bos")
            
        for epoch in range(epochs):
            y_pred = self.forward(X)
            
            loss_value = self.loss_func.forward(y_pred, y)
            
            d_loss = self.loss_func.backward(y_pred, y)
            self.backward(d_loss)
            
            self.optimizer.step(self)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch} | Loss: {loss_value:.4f}")