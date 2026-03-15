import numpy as np

try:
    from autograd.tensor import Tensor
    from losses.losses import BinaryCrossEntropy
    from optimizer.gradient_descent import GradientDescent
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    _SRC_PATH = Path(__file__).resolve().parent.parent / "src"
    if str(_SRC_PATH) not in sys.path:
        sys.path.insert(0, str(_SRC_PATH))

    from autograd.tensor import Tensor
    from losses.losses import BinaryCrossEntropy
    from optimizer.gradient_descent import GradientDescent


def train_binary_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    lr=0.01,
    epochs=100,
    verbose_every=0,
):
    loss_fn = BinaryCrossEntropy()
    optimizer = GradientDescent(model.parameters(), lr=lr)

    X_train_tensor = Tensor(X_train)
    X_val_tensor = Tensor(X_val)

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(1, epochs + 1):
        train_pred = model.forward(X_train_tensor)
        train_loss = loss_fn(train_pred, y_train)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        val_pred = model.forward(X_val_tensor)
        val_loss = loss_fn(val_pred, y_val)

        history["train_loss"].append(float(train_loss.data))
        history["val_loss"].append(float(val_loss.data))

        if verbose_every and (epoch == 1 or epoch % verbose_every == 0 or epoch == epochs):
            print(
                f"epoch {epoch:4d} | train_loss={train_loss.data:.6f} | val_loss={val_loss.data:.6f}"
            )

    return history


def evaluate_binary_model(model, X_test, y_test, threshold=0.5, loss_fn=None):
    if loss_fn is None:
        loss_fn = BinaryCrossEntropy()

    pred = model.forward(Tensor(X_test))
    loss = float(loss_fn(pred, y_test).data)

    y_prob = pred.data
    y_hat = (y_prob >= threshold).astype(float)
    acc = float(np.mean(y_hat == y_test))

    return {
        "test_loss": loss,
        "test_acc": acc,
        "y_prob": y_prob,
        "y_hat": y_hat,
    }


def collect_weight_grad_stats(model):
    stats = []
    dense_idx = 0

    for layer in model.layers:
        if hasattr(layer, "W") and hasattr(layer, "b"):
            dense_idx += 1

            w = layer.W.data.reshape(-1)
            g = layer.W.grad.reshape(-1)

            stats.append(
                {
                    "layer": f"Dense-{dense_idx}",
                    "w_mean": float(w.mean()),
                    "w_std": float(w.std()),
                    "g_mean": float(g.mean()),
                    "g_std": float(g.std()),
                }
            )

    return stats
