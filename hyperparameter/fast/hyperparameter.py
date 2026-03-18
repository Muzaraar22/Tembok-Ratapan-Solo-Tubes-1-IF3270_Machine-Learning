from .data import load_and_split_binary_classification
from .training import run_model_experiment, plot_dense_distribution_grid


DEFAULT_SINGLE_MODEL = {
    "hidden_layers": (64, 64, 64),
    "hidden_activation": "relu",
    "batch_size": None,
    "lr": 0.01,
    "epochs": 150,
    "init": "normal",
    "init_seed": None,
    "uniform_lower": -1.0,
    "uniform_upper": 1.0,
    "normal_mean": 0.0,
    "normal_var": 1.0,
    "l1": 0.0,
    "l2": 0.0,
    "loss_name": "mse",
    "optimizer_name": "sgd",
    "adamw_beta1": 0.9,
    "adamw_beta2": 0.999,
    "adamw_eps": 1e-8,
    "adamw_weight_decay": 0.01,
    "verbose": 0,
    "every_verbose": 1,
}

DEFAULT_WIDTH_CONFIGS = [[16], [32], [64]]
DEFAULT_DEPTH_CONFIGS = [[64], [64, 64], [64, 64, 64]]
DEFAULT_ACTIVATIONS = ["relu", "sigmoid", "tanh", "linear"]
DEFAULT_LEARNING_RATES = [0.001, 0.01, 0.05]
DEFAULT_WEIGHT_INITS = ["zero", "uniform", "normal", "xavier", "he"]


def run_model(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    hidden_layers=(64, 64, 64),
    hidden_activation="relu",
    batch_size=None,
    lr=0.01,
    epochs=150,
    init="normal",
    init_seed=None,
    uniform_lower=-1.0,
    uniform_upper=1.0,
    normal_mean=0.0,
    normal_var=1.0,
    l1=0.0,
    l2=0.0,
    loss_name="mse",
    optimizer_name="sgd",
    adamw_beta1=0.9,
    adamw_beta2=0.999,
    adamw_eps=1e-8,
    adamw_weight_decay=0.01,
    verbose=0,
    every_verbose=1,
    everyVerbose=None,
    experiment_name=None,
    extra_result_fields=None,
):
    if everyVerbose is not None:
        every_verbose = everyVerbose

    return run_model_experiment(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        hidden_layers=hidden_layers,
        hidden_activation=hidden_activation,
        batch_size=batch_size,
        lr=lr,
        epochs=epochs,
        init=init,
        init_seed=init_seed,
        uniform_lower=uniform_lower,
        uniform_upper=uniform_upper,
        normal_mean=normal_mean,
        normal_var=normal_var,
        l1=l1,
        l2=l2,
        loss_name=loss_name,
        optimizer_name=optimizer_name,
        adamw_beta1=adamw_beta1,
        adamw_beta2=adamw_beta2,
        adamw_eps=adamw_eps,
        adamw_weight_decay=adamw_weight_decay,
        verbose=verbose,
        every_verbose=every_verbose,
        experiment_name=experiment_name,
        extra_result_fields=extra_result_fields,
    )
