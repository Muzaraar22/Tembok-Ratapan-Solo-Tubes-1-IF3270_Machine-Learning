try:
    from src.nn.activations import Linear, ReLU, Sigmoid, Tanh
    from src.nn.layers import Dense
    from src.nn.model import FFNN
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    _SRC_PATH = Path(__file__).resolve().parent.parent / "src"
    if str(_SRC_PATH) not in sys.path:
        sys.path.insert(0, str(_SRC_PATH))

    from nn.activations import Linear, ReLU, Sigmoid, Tanh
    from nn.layers import Dense
    from nn.model import FFNN


def _activation_by_name(name):
    key = name.strip().lower()
    mapping = {
        "relu": ReLU,
        "sigmoid": Sigmoid,
        "tanh": Tanh,
        "linear": Linear,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported activation: {name}")
    return mapping[key]


def build_binary_ffnn(
    input_dim,
    hidden_layers,
    hidden_activation="relu",
    init="normal",
    init_seed=None,
    uniform_lower=-1.0,
    uniform_upper=1.0,
    normal_mean=0.0,
    normal_var=1.0,
):
    model = FFNN()
    prev_dim = input_dim
    activation_cls = _activation_by_name(hidden_activation)

    for units in hidden_layers:
        model.add(
            Dense(
                prev_dim,
                int(units),
                init=init,
                seed=init_seed,
                uniform_lower=uniform_lower,
                uniform_upper=uniform_upper,
                normal_mean=normal_mean,
                normal_var=normal_var,
            )
        )
        model.add(activation_cls())
        prev_dim = int(units)

    model.add(
        Dense(
            prev_dim,
            1,
            init=init,
            seed=init_seed,
            uniform_lower=uniform_lower,
            uniform_upper=uniform_upper,
            normal_mean=normal_mean,
            normal_var=normal_var,
        )
    )
    model.add(Sigmoid())
    return model
