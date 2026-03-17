import numpy as np

class Layer:
    def __init__(self):
        self.trainable = False 
        self.x = None          

    def forward(self, x):
        raise NotImplementedError

    def backward(self, d_out):
        raise NotImplementedError

class Dense(Layer):
    def __init__(
        self,
        input_size,
        output_size,
        init="uniform",
        seed=None,
        uniform_lower=-1.0,
        uniform_upper=1.0,
        normal_mean=0.0,
        normal_variance=1.0,
        l1=0.0,
        l2=0.0,
    ):
        super().__init__()
        self.trainable = True

        if uniform_lower > uniform_upper:
            raise ValueError("uniform lower mana bisa lebih besar dari uniform upper, mikir kids")

        if normal_variance < 0:
            raise ValueError("normal variance ga bisa negatif")

        if l1 < 0 or l2 < 0:
            raise ValueError("l1 and l2 must be non-negative")

        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.init = str(init).strip().lower()
        self.seed = seed
        self.uniform_lower = float(uniform_lower)
        self.uniform_upper = float(uniform_upper)
        self.normal_mean = float(normal_mean)
        self.normal_variance = float(normal_variance)
        self.l1 = float(l1)
        self.l2 = float(l2)

        rng = np.random.default_rng(seed)
        self.W = self._initialize_array(rng, (self.input_size, self.output_size))
        self.b = self._initialize_array(rng, (1, self.output_size))
        
        self.dW = None
        self.db = None

    def _initialize_array(self, rng, shape):
        is_bias = len(shape) == 2 and shape[0] == 1

        if self.init == "zero":
            return np.zeros(shape)

        if self.init == "uniform":
            return rng.uniform(self.uniform_lower, self.uniform_upper, size=shape)

        if self.init == "normal":
            return rng.normal(self.normal_mean, np.sqrt(self.normal_variance), size=shape)

        if self.init == "xavier":
            if is_bias:
                return np.zeros(shape)
            fan_in, fan_out = shape
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=shape)

        if self.init == "he":
            if is_bias:
                return np.zeros(shape)
            fan_in = shape[0]
            std = np.sqrt(2.0 / fan_in)
            return rng.normal(0.0, std, size=shape)

        raise ValueError(f"Unsupported initialization method: {self.init}")

    def forward(self, x):
        self.x = x
        return np.dot(x, self.W) + self.b

    def backward(self, d_out):
        self.dW = np.dot(self.x.T, d_out)
        self.db = np.sum(d_out, axis=0, keepdims=True)

        if self.l1 > 0:
            self.dW += self.l1 * np.sign(self.W)
            self.db += self.l1 * np.sign(self.b)

        if self.l2 > 0:
            self.dW += 2.0 * self.l2 * self.W
            self.db += 2.0 * self.l2 * self.b
        
        d_input = np.dot(d_out, self.W.T)
        
        return d_input

    def regularization_loss(self):
        reg = 0.0

        if self.l1 > 0:
            reg += self.l1 * (np.sum(np.abs(self.W)) + np.sum(np.abs(self.b)))

        if self.l2 > 0:
            reg += self.l2 * (np.sum(self.W ** 2) + np.sum(self.b ** 2))

        return float(reg)

    def get_weight_distribution(self):
        return {
            "W": self.W.reshape(-1).copy(),
            "b": self.b.reshape(-1).copy(),
        }

    def get_gradient_distribution(self):
        dW = np.zeros_like(self.W) if self.dW is None else self.dW
        db = np.zeros_like(self.b) if self.db is None else self.db
        return {
            "dW": dW.reshape(-1).copy(),
            "db": db.reshape(-1).copy(),
        }

    def get_config(self):
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "init": self.init,
            "seed": self.seed,
            "uniform_lower": self.uniform_lower,
            "uniform_upper": self.uniform_upper,
            "normal_mean": self.normal_mean,
            "normal_variance": self.normal_variance,
            "l1": self.l1,
            "l2": self.l2,
        }

    def set_weights(self, W, b):
        self.W = np.array(W, dtype=float)
        self.b = np.array(b, dtype=float)