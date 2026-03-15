from .data import load_and_split_binary_classification
from .training import run_model_experiment


DEFAULT_SINGLE_MODEL = {
    "hidden_layers": (64, 64, 64),
    "hidden_activation": "relu",
    "lr": 0.01,
    "epochs": 150,
    "init": "normal",
    "verbose_every": 30,
}

DEFAULT_WIDTH_CONFIGS = [[16], [32], [64]]
DEFAULT_DEPTH_CONFIGS = [[64], [64, 64], [64, 64, 64]]
DEFAULT_ACTIVATIONS = ["relu", "sigmoid", "tanh", "linear"]
DEFAULT_LEARNING_RATES = [0.001, 0.01, 0.05]
DEFAULT_WEIGHT_INITS = ["zero", "uniform", "normal"]


def run_model(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    hidden_layers=(64, 64, 64),
    hidden_activation="relu",
    lr=0.01,
    epochs=150,
    init="normal",
    verbose_every=30,
    experiment_name=None,
    extra_result_fields=None,
):
    return run_model_experiment(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        hidden_layers=hidden_layers,
        hidden_activation=hidden_activation,
        lr=lr,
        epochs=epochs,
        init=init,
        verbose_every=verbose_every,
        experiment_name=experiment_name,
        extra_result_fields=extra_result_fields,
    )
