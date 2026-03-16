import numpy as np

class Loss:
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        raise NotImplementedError
        
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        raise NotImplementedError

class MeanSquaredError(Loss):
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return np.mean((y_pred - y_true) ** 2)
        
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        n = y_true.shape[0]
        
        return 2.0 * (y_pred - y_true) / n


class BinaryCrossEntropy(Loss):
    def __init__(self, eps: float = 1e-9):
        self.eps = eps

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred_clip = np.clip(y_pred, self.eps, 1.0 - self.eps)
        return float(
            -np.mean(
                y_true * np.log(y_pred_clip)
                + (1.0 - y_true) * np.log(1.0 - y_pred_clip)
            )
        )

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        y_pred_clip = np.clip(y_pred, self.eps, 1.0 - self.eps)
        n = y_true.shape[0]
        return (
            -(y_true / y_pred_clip)
            + ((1.0 - y_true) / (1.0 - y_pred_clip))
        ) / n


class CategoricalCrossEntropy(Loss):
    def __init__(self, eps: float = 1e-9):
        self.eps = eps

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred_clip = np.clip(y_pred, self.eps, 1.0)
        return float(-np.mean(np.sum(y_true * np.log(y_pred_clip), axis=1)))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        y_pred_clip = np.clip(y_pred, self.eps, 1.0)
        n = y_true.shape[0]
        return -(y_true / y_pred_clip) / n