import numpy as np

try:
    from src.fast.losses import (
        MeanSquaredError,
        BinaryCrossEntropy,
        CategoricalCrossEntropy,
    )
    from src.fast.optimizers import SGD, AdamW
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    _SRC_PATH = Path(__file__).resolve().parent.parent / "src"
    if str(_SRC_PATH) not in sys.path:
        sys.path.insert(0, str(_SRC_PATH))

    from fast.losses import (
        MeanSquaredError,
        BinaryCrossEntropy,
        CategoricalCrossEntropy,
    )
    from fast.optimizers import SGD, AdamW


def _build_loss(loss_name):
    key = str(loss_name).strip().lower()
    if key in {"mse", "mean_squared_error"}:
        return MeanSquaredError(), "mse"
    if key in {"bce", "binary_cross_entropy"}:
        return BinaryCrossEntropy(), "bce"
    if key in {"cce", "categorical_cross_entropy"}:
        return CategoricalCrossEntropy(), "cce"
    raise ValueError(f"Unsupported loss_name: {loss_name}")


def _build_optimizer(
    optimizer_name,
    lr,
    adamw_beta1=0.9,
    adamw_beta2=0.999,
    adamw_eps=1e-8,
    adamw_weight_decay=0.01,
):
    key = str(optimizer_name).strip().lower()
    if key == "sgd":
        return SGD(learning_rate=lr), "sgd"
    if key == "adamw":
        return (
            AdamW(
                learning_rate=lr,
                beta1=adamw_beta1,
                beta2=adamw_beta2,
                eps=adamw_eps,
                weight_decay=adamw_weight_decay,
            ),
            "adamw",
        )
    raise ValueError(f"Unsupported optimizer_name: {optimizer_name}")


def train_binary_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    lr=0.01,
    epochs=100,
    batch_size=None,
    verbose=0,
    every_verbose=1,
    loss_name="mse",
    optimizer_name="sgd",
    adamw_beta1=0.9,
    adamw_beta2=0.999,
    adamw_eps=1e-8,
    adamw_weight_decay=0.01,
):
    loss_fn, loss_name_norm = _build_loss(loss_name)
    optimizer, optimizer_name_norm = _build_optimizer(
        optimizer_name=optimizer_name,
        lr=lr,
        adamw_beta1=adamw_beta1,
        adamw_beta2=adamw_beta2,
        adamw_eps=adamw_eps,
        adamw_weight_decay=adamw_weight_decay,
    )
    model.compile(loss=loss_fn, optimizer=optimizer)

    return model.fit(
        np.asarray(X_train, dtype=float),
        np.asarray(y_train, dtype=float),
        epochs=epochs,
        batch_size=batch_size,
        X_val=np.asarray(X_val, dtype=float),
        y_val=np.asarray(y_val, dtype=float),
        verbose=verbose,
        every_verbose=every_verbose,
    ), loss_name_norm, optimizer_name_norm


def evaluate_binary_model(model, X_test, y_test, threshold=0.5, loss_name="mse"):
    X_test_np = np.asarray(X_test, dtype=float)
    y_test_np = np.asarray(y_test, dtype=float)

    y_prob = model.predict(X_test_np)
    loss_fn, _ = _build_loss(loss_name)
    loss = float(loss_fn.forward(y_prob, y_test_np))
    y_hat = (y_prob >= threshold).astype(float)
    acc = float(np.mean(y_hat == y_test_np))

    return {
        "test_loss": loss,
        "test_acc": acc,
        "y_prob": y_prob,
        "y_hat": y_hat,
    }


def collect_weight_grad_stats(model):
    stats = []
    dense_layers = [layer for layer in model.layers if hasattr(layer, "get_weight_distribution")]

    for dense_idx, layer in enumerate(dense_layers, start=1):
        w_dist = layer.get_weight_distribution()
        g_dist = layer.get_gradient_distribution()
        w = w_dist["W"]
        g = g_dist["dW"]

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


def run_model_experiment(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    hidden_layers,
    hidden_activation="relu",
    lr=0.01,
    epochs=100,
    batch_size=None,
    init="normal",
    init_seed=None,
    uniform_lower=-1.0,
    uniform_upper=1.0,
    normal_mean=0.0,
    normal_var=1.0,
    l1=0.0,
    l2=0.0,
    verbose=0,
    every_verbose=1,
    loss_name="mse",
    optimizer_name="sgd",
    adamw_beta1=0.9,
    adamw_beta2=0.999,
    adamw_eps=1e-8,
    adamw_weight_decay=0.01,
    experiment_name=None,
    extra_result_fields=None,
):
    from .modeling import build_binary_ffnn

    model = build_binary_ffnn(
        input_dim=X_train.shape[1],
        hidden_layers=hidden_layers,
        hidden_activation=hidden_activation,
        init=init,
        init_seed=init_seed,
        uniform_lower=uniform_lower,
        uniform_upper=uniform_upper,
        normal_mean=normal_mean,
        normal_var=normal_var,
        l1=l1,
        l2=l2,
    )

    history, loss_name_norm, optimizer_name_norm = train_binary_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        every_verbose=every_verbose,
        loss_name=loss_name,
        optimizer_name=optimizer_name,
        adamw_beta1=adamw_beta1,
        adamw_beta2=adamw_beta2,
        adamw_eps=adamw_eps,
        adamw_weight_decay=adamw_weight_decay,
    )

    metrics = evaluate_binary_model(model, X_test, y_test, loss_name=loss_name_norm)

    result = {
        "name": experiment_name if experiment_name is not None else f"hidden={list(hidden_layers)}",
        "hidden_layers": list(hidden_layers),
        "hidden_activation": hidden_activation,
        "lr": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "init": init,
        "init_seed": init_seed,
        "uniform_lower": uniform_lower,
        "uniform_upper": uniform_upper,
        "normal_mean": normal_mean,
        "normal_var": normal_var,
        "l1": l1,
        "l2": l2,
        "loss_name": loss_name_norm,
        "optimizer_name": optimizer_name_norm,
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "test_loss": metrics["test_loss"],
        "test_acc": metrics["test_acc"],
        "weight_grad_stats": collect_weight_grad_stats(model),
        "model": model,
    }

    if extra_result_fields:
        result.update(extra_result_fields)

    return result


def plot_dense_distribution_grid(runs, distribution_type, experiment_title, max_layers=4, bins=40):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required for plotting. Install with: pip install matplotlib")
    
    getter_name = "get_weight_distributions" if distribution_type == "weight" else "get_gradient_distributions"
    value_key = "W" if distribution_type == "weight" else "dW"
    x_label = "Weight Value" if distribution_type == "weight" else "Gradient Value"
    title_label = "Weight" if distribution_type == "weight" else "Gradient"

    available_layers = [
        len(getattr(result["model"], getter_name)())
        for _, result in runs
    ]
    num_layers = min(max_layers, max(available_layers, default=0))

    if num_layers == 0:
        print("Tidak ada layer Dense yang bisa divisualisasikan.")
        return

    ncols = 2
    nrows = (num_layers + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows), squeeze=False)
    axes = axes.flatten()

    for layer_idx in range(num_layers):
        ax = axes[layer_idx]
        for label, result in runs:
            distributions = getattr(result["model"], getter_name)()
            if layer_idx not in distributions:
                continue
            ax.hist(distributions[layer_idx][value_key], bins=bins, alpha=0.35, label=label)

        ax.set_title(f"Dense Layer {layer_idx + 1}")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    for ax in axes[num_layers:]:
        ax.axis("off")

    fig.suptitle(f"{title_label} Distribution - {experiment_title} (4 Dense Layer Pertama)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
