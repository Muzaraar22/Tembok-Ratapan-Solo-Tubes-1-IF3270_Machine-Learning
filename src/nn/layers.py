import numpy as np
from autograd.tensor import Tensor


class Dense:

    def __init__(
        self,
        in_features,
        out_features,
        init="uniform",
        seed=None,
        uniform_lower=-1.0,
        uniform_upper=1.0,
        normal_mean=0.0,
        normal_var=1.0,
    ):
        if normal_var < 0:
            raise ValueError("normal_var must be non-negative")

        if uniform_lower > uniform_upper:
            raise ValueError("uniform_lower must be less than or equal to uniform_upper")

        rng = np.random.default_rng(seed)

        W = self._initialize_array(
            rng=rng,
            shape=(in_features, out_features),
            init=init,
            uniform_lower=uniform_lower,
            uniform_upper=uniform_upper,
            normal_mean=normal_mean,
            normal_var=normal_var,
        )
        b = self._initialize_array(
            rng=rng,
            shape=(1, out_features),
            init=init,
            uniform_lower=uniform_lower,
            uniform_upper=uniform_upper,
            normal_mean=normal_mean,
            normal_var=normal_var,
        )

        self.W = Tensor(W)
        self.b = Tensor(b)


    def _initialize_array(
        self,
        rng,
        shape,
        init,
        uniform_lower,
        uniform_upper,
        normal_mean,
        normal_var,
    ):
        if init == "zero":
            return np.zeros(shape)

        if init == "uniform":
            return rng.uniform(uniform_lower, uniform_upper, size=shape)

        if init == "normal":
            return rng.normal(normal_mean, np.sqrt(normal_var), size=shape)

        raise ValueError(f"Unsupported initialization method: {init}")


    def forward(self, x):
        return x @ self.W + self.b


    def parameters(self):
        return [self.W, self.b]