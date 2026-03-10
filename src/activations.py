import numpy as np

class Dense:
    def __init__(self, input_features: int, output_features: int, init_method: str = 'uniform', **init_params):
        self.input_features = input_features
        self.output_features = output_features
        self.W = None
        self.b = np.zeros((1, output_features))
        self._initialize_weights(init_method, **init_params)

    def _initialize_weights(self, method: str, **kwargs):
        if 'seed' in kwargs and kwargs['seed'] is not None:
            np.random.seed(kwargs['seed']) #klo ada param seed, atur
            
        if method == 'zero':
            self.W = np.zeros((self.input_features, self.output_features))
        elif method == 'uniform':
            low = kwargs.get('lower_bound', -1.0)
            high = kwargs.get('upper_bound', 1.0)
            self.W = np.random.uniform(low, high, (self.input_features, self.output_features))
        elif method == 'normal':
            mean = kwargs.get('mean', 0.0)
            variance = kwargs.get('variance', 1.0)
            std_dev = np.sqrt(variance) 
            self.W = np.random.normal(mean, std_dev, (self.input_features, self.output_features))
        else:
            raise ValueError(f"'{method}' tidak ada, pilih 'zero'/'uniform'/'normal'.")

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x # simpan x mentah untuk backward
        self.out = np.dot(x, self.W) + self.b
        return self.out

    # dNet/dW. dOut di sini sudah menjadi dLoss/dNet (dari dLoss/dOut * dOut/dNet)
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        self.dW = np.dot(self.x.T, d_out)
        self.db = np.sum(d_out, axis=0, keepdims=True)
        return np.dot(d_out, self.W.T)


#btw di bawah ini sblm panggil forward, inputnya itu dari forward Dense (Net)
#backward di sini adalah dL/dNet Outputnya. dan derivative yang dimaksud itu dOut/dNet

class Linear: # f(x) = x
    def forward(self, x: np.ndarray) -> np.ndarray:
        return x
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        derivative = np.ones_like(d_out)
        return derivative * d_out

class ReLU: # f(x) = max(0, x)
    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        derivative = np.where(self.x > 0, 1, 0)
        return derivative * d_out

class Sigmoid:
    def forward(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        derivative = self.out * (1 - self.out)
        return derivative * d_out

class Tanh:
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x #simpan x untuk backward
        return np.tanh(x)
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        sech = 2 / (np.exp(self.x) + np.exp(-self.x))
        derivative = sech**2 # ini sbnrnya bisa pake 1-tanh(x)**2 (dari self forward bisa)
        return derivative * d_out


class Softmax:
    def forward(self, x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        self.out = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return self.out
        
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        d_input = np.zeros_like(d_out)
        for i in range(len(self.out)):
            s = self.out[i].reshape(-1, 1)
            n = len(s)
            jacobian_matrix = np.zeros((n, n))
            
            for j in range(n):
                for k in range(n):
                    delta_jk = 1.0 if j == k else 0.0
                    jacobian_matrix[j, k] = s[j] * (delta_jk - s[k])

            # dLoss/dNet
            d_input[i] = np.dot(jacobian_matrix, d_out[i])
            
        return d_input