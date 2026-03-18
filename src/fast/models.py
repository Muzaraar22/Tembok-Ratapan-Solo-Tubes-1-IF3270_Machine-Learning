import numpy as np
import pickle

from .layers import Dense
from .activations import Linear, ReLU, Sigmoid, Tanh, Softmax
from .losses import MeanSquaredError, BinaryCrossEntropy, CategoricalCrossEntropy
from .optimizers import SGD, AdamW

class Sequential:
    def __init__(self):
        self.layers = []
        self.loss_func = None
        self.optimizer = None
        
    def add(self, layer):
        self.layers.append(layer)
        
    def compile(self, loss, optimizer=None):
        self.loss_func = loss
        self.optimizer = SGD() if optimizer is None else optimizer
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x
        
    def backward(self, d_loss: np.ndarray):
        for layer in reversed(self.layers):
            d_loss = layer.backward(d_loss)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def _regularization_loss(self) -> float:
        reg_loss = 0.0
        for layer in self.layers:
            if hasattr(layer, "regularization_loss"):
                reg_loss += float(layer.regularization_loss())
        return reg_loss

    def _run_train_step(self, X: np.ndarray, y: np.ndarray):
        y_pred = self.forward(X)
        data_loss = float(self.loss_func.forward(y_pred, y))
        reg_loss = self._regularization_loss()
        total_loss = data_loss + reg_loss

        d_loss = self.loss_func.backward(y_pred, y)
        self.backward(d_loss)
        self.optimizer.step(self)

        return total_loss, data_loss, reg_loss

    def _run_eval_step(self, X: np.ndarray, y: np.ndarray):
        y_pred = self.forward(X)
        data_loss = float(self.loss_func.forward(y_pred, y))
        reg_loss = self._regularization_loss()
        total_loss = data_loss + reg_loss
        return total_loss, data_loss, reg_loss

    def _print_progress(self, epoch, epochs, train_loss, val_loss):
        progress = (epoch + 1) / epochs
        bar_len = 30
        filled = int(bar_len * progress)
        bar = "=" * filled + "-" * (bar_len - filled)
        val_info = "" if val_loss is None else f" | val_loss={val_loss:.6f}"
        print(
            f"[{bar}] epoch {epoch + 1}/{epochs} "
            f"| train_loss={train_loss:.6f}{val_info}"
        )
            
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        batch_size: int | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        verbose: int = 0,
        every_verbose: int = 1,
    ):
        if self.loss_func is None or self.optimizer is None:
            raise ValueError("Compile dulu bos")

        if verbose not in (0, 1):
            raise ValueError("verbose must be 0 or 1")

        if epochs <= 0:
            raise ValueError("epochs must be positive")

        if every_verbose <= 0:
            raise ValueError("every_verbose must be positive")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")

        n_samples = int(X.shape[0])
        if batch_size is None:
            effective_batch_size = n_samples
        else:
            if int(batch_size) <= 0:
                raise ValueError("batch_size must be positive")
            effective_batch_size = min(int(batch_size), n_samples)

        history = {
            "train_loss": [],
            "val_loss": [],
            "train_data_loss": [],
            "train_reg_loss": [],
            "val_data_loss": [],
            "val_reg_loss": [],
        }
            
        for epoch in range(epochs):
            total_loss_sum = 0.0
            data_loss_sum = 0.0
            reg_loss_sum = 0.0

            for start in range(0, n_samples, effective_batch_size):
                end = min(start + effective_batch_size, n_samples)
                X_batch = X[start:end]
                y_batch = y[start:end]

                batch_total, batch_data, batch_reg = self._run_train_step(X_batch, y_batch)
                batch_n = end - start

                total_loss_sum += batch_total * batch_n
                data_loss_sum += batch_data * batch_n
                reg_loss_sum += batch_reg * batch_n

            train_total = total_loss_sum / n_samples
            train_data = data_loss_sum / n_samples
            train_reg = reg_loss_sum / n_samples

            history["train_loss"].append(train_total)
            history["train_data_loss"].append(train_data)
            history["train_reg_loss"].append(train_reg)

            val_total = None
            if X_val is not None and y_val is not None:
                val_total, val_data, val_reg = self._run_eval_step(X_val, y_val)
                history["val_loss"].append(val_total)
                history["val_data_loss"].append(val_data)
                history["val_reg_loss"].append(val_reg)

            should_print = (
                verbose == 1
                and (
                    epoch == 0
                    or (epoch + 1) % every_verbose == 0
                    or epoch == epochs - 1
                )
            )

            if should_print:
                self._print_progress(epoch, epochs, train_total, val_total)

        return history

    def get_weight_distributions(self, layer_indices=None):
        dense_layers = [layer for layer in self.layers if hasattr(layer, "get_weight_distribution")]

        if layer_indices is None:
            layer_indices = list(range(len(dense_layers)))

        distributions = {}
        for idx in layer_indices:
            if idx < 0 or idx >= len(dense_layers):
                raise IndexError(f"Dense layer index out of range: {idx}")
            distributions[idx] = dense_layers[idx].get_weight_distribution()

        return distributions

    def get_gradient_distributions(self, layer_indices=None):
        dense_layers = [layer for layer in self.layers if hasattr(layer, "get_gradient_distribution")]

        if layer_indices is None:
            layer_indices = list(range(len(dense_layers)))

        distributions = {}
        for idx in layer_indices:
            if idx < 0 or idx >= len(dense_layers):
                raise IndexError(f"Dense layer index out of range: {idx}")
            distributions[idx] = dense_layers[idx].get_gradient_distribution()

        return distributions

    def save(self, filepath):
        optimizer_info = None
        if self.optimizer is not None:
            if hasattr(self.optimizer, "get_config"):
                optimizer_info = self.optimizer.get_config()
            else:
                optimizer_info = {
                    "name": self.optimizer.__class__.__name__,
                    "learning_rate": getattr(self.optimizer, "learning_rate", None),
                }

        payload = {
            "layers": [],
            "loss": self.loss_func.__class__.__name__ if self.loss_func is not None else None,
            "optimizer": optimizer_info,
        }

        for layer in self.layers:
            entry = {
                "class_name": layer.__class__.__name__,
            }
            if isinstance(layer, Dense):
                entry["config"] = layer.get_config()
                entry["weights"] = layer.W
                entry["bias"] = layer.b
            payload["layers"].append(entry)

        with open(filepath, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, filepath):
        layer_map = {
            "Dense": Dense,
            "Linear": Linear,
            "ReLU": ReLU,
            "Sigmoid": Sigmoid,
            "Tanh": Tanh,
            "Softmax": Softmax,
        }

        with open(filepath, "rb") as f:
            payload = pickle.load(f)

        model = cls()

        for entry in payload.get("layers", []):
            class_name = entry["class_name"]
            if class_name not in layer_map:
                raise ValueError(f"Unsupported layer class in saved model: {class_name}")

            if class_name == "Dense":
                layer = Dense(**entry["config"])
                layer.set_weights(entry["weights"], entry["bias"])
            else:
                layer = layer_map[class_name]()

            model.add(layer)

        loss_name = payload.get("loss")
        opt_info = payload.get("optimizer", {})

        if loss_name == "MeanSquaredError":
            model.loss_func = MeanSquaredError()
        elif loss_name == "BinaryCrossEntropy":
            model.loss_func = BinaryCrossEntropy()
        elif loss_name == "CategoricalCrossEntropy":
            model.loss_func = CategoricalCrossEntropy()

        if opt_info.get("name") == "SGD":
            model.optimizer = SGD(learning_rate=opt_info.get("learning_rate", 0.01))
        elif opt_info.get("name") == "AdamW":
            model.optimizer = AdamW(
                learning_rate=opt_info.get("learning_rate", 0.001),
                beta1=opt_info.get("beta1", 0.9),
                beta2=opt_info.get("beta2", 0.999),
                eps=opt_info.get("eps", 1e-8),
                weight_decay=opt_info.get("weight_decay", 0.01),
            )

        return model