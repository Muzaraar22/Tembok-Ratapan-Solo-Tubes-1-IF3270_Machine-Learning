try:
    from src.fast.activations import Linear, ReLU, Sigmoid, Tanh
    from src.fast.layers import Dense
    from src.fast.models import Sequential
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    _SRC_PATH = Path(__file__).resolve().parent.parent / "src"
    if str(_SRC_PATH) not in sys.path:
        sys.path.insert(0, str(_SRC_PATH))

    from fast.activations import Linear, ReLU, Sigmoid, Tanh
    from fast.layers import Dense
    from fast.models import Sequential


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
    l1=0.0,
    l2=0.0,
):
    model = Sequential()
    prev_dim = input_dim
    activation_cls = _activation_by_name(hidden_activation)

    for layer_idx, units in enumerate(hidden_layers):
        layer_seed = None if init_seed is None else int(init_seed) + layer_idx
        model.add(
            Dense(
                input_size=prev_dim,
                output_size=int(units),
                init=init,
                seed=layer_seed,
                uniform_lower=uniform_lower,
                uniform_upper=uniform_upper,
                normal_mean=normal_mean,
                normal_variance=normal_var,
                l1=l1,
                l2=l2,
            )
        )
        model.add(activation_cls())
        prev_dim = int(units)

    output_seed = None if init_seed is None else int(init_seed) + len(hidden_layers)
    model.add(
        Dense(
            input_size=prev_dim,
            output_size=1,
            init=init,
            seed=output_seed,
            uniform_lower=uniform_lower,
            uniform_upper=uniform_upper,
            normal_mean=normal_mean,
            normal_variance=normal_var,
            l1=l1,
            l2=l2,
        )
    )
    model.add(Sigmoid())
    return model
