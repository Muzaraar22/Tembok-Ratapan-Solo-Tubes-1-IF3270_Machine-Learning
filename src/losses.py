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
    def __init__(self, epsilon: float = 1e-12):
        self.epsilon = epsilon
        self._cce = CategoricalCrossEntropy(epsilon=epsilon)

    def _binary_to_two_class(self, y_pred: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1.0 - self.epsilon)
        y_pred_two_class = np.concatenate([1.0 - y_pred_clipped, y_pred_clipped], axis=1)
        y_true_two_class = np.concatenate([1.0 - y_true, y_true], axis=1)
        return y_pred_two_class, y_true_two_class

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred_two_class, y_true_two_class = self._binary_to_two_class(y_pred, y_true)
        return self._cce.forward(y_pred_two_class, y_true_two_class)

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        y_pred_two_class, y_true_two_class = self._binary_to_two_class(y_pred, y_true)
        d_two_class = self._cce.backward(y_pred_two_class, y_true_two_class)
        return d_two_class[:, [1]] - d_two_class[:, [0]]

class CategoricalCrossEntropy(Loss):
    def __init__(self, epsilon: float = 1e-12):
        self.epsilon = epsilon

    def _to_one_hot(self, y_true: np.ndarray, num_classes: int) -> np.ndarray:
        if y_true.ndim == 1:
            one_hot = np.zeros((y_true.shape[0], num_classes))
            one_hot[np.arange(y_true.shape[0]), y_true.astype(int)] = 1.0
            return one_hot
        return y_true

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1.0 - self.epsilon)
        y_true_oh = self._to_one_hot(y_true, y_pred.shape[1])
        per_sample_loss = -np.sum(y_true_oh * np.log(y_pred_clipped), axis=1)
        return np.mean(per_sample_loss)

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1.0 - self.epsilon)
        y_true_oh = self._to_one_hot(y_true, y_pred.shape[1])
        n = y_true_oh.shape[0]
        return -y_true_oh / (y_pred_clipped * n)