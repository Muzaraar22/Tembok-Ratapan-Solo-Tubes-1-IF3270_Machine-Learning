from .modeling import build_binary_ffnn
from .training import collect_weight_grad_stats, evaluate_binary_model, train_binary_model


DEFAULT_LEARNING_RATES = [0.001, 0.01, 0.05]


def run_learning_rate_experiment(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    lr,
    base_hidden_layers=(64, 64, 64),
    hidden_activation="relu",
    epochs=100,
    init="normal",
    verbose_every=0,
):
    model = build_binary_ffnn(
        input_dim=X_train.shape[1],
        hidden_layers=base_hidden_layers,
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
        "name": f"lr={lr}",
        "lr": lr,
        "base_hidden_layers": list(base_hidden_layers),
        "hidden_activation": hidden_activation,
        "epochs": epochs,
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "test_loss": metrics["test_loss"],
        "test_acc": metrics["test_acc"],
        "weight_grad_stats": collect_weight_grad_stats(model),
        "model": model,
    }
