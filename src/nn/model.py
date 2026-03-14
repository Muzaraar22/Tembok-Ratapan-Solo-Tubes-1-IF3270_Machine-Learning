class FFNN:

    def __init__(self):
        self.layers = []


    def add(self, layer):
        self.layers.append(layer)


    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)

        return x


    def parameters(self):
        params = []

        for layer in self.layers:
            if hasattr(layer, "parameters"):
                params.extend(layer.parameters())

        return params