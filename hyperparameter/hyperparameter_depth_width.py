from .modeling import build_binary_ffnn
from .training import collect_weight_grad_stats, evaluate_binary_model, train_binary_model


DEFAULT_WIDTH_CONFIGS = [
    [16],
    [32],
    [64],
]

DEFAULT_DEPTH_CONFIGS = [
    [64],
    [64, 64],
    [64, 64, 64],
]


def run_depth_width_experiment(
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
    init="normal",
    verbose_every=0,
):
    model = build_binary_ffnn(
        input_dim=X_train.shape[1],
        hidden_layers=hidden_layers,
        hidden_activation=hidden_activation,
        init=init,
    )

    history = train_binary_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        lr=lr,
        epochs=epochs,
        verbose_every=verbose_every,
    )

    metrics = evaluate_binary_model(model, X_test, y_test)

    return {
        "name": f"hidden={hidden_layers}",
        "hidden_layers": list(hidden_layers),
        "hidden_activation": hidden_activation,
        "lr": lr,
        "epochs": epochs,
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "test_loss": metrics["test_loss"],
        "test_acc": metrics["test_acc"],
        "weight_grad_stats": collect_weight_grad_stats(model),
        "model": model,
    }
