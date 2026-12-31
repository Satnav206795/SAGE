import torch.nn as nn
from .params import ModelParameters

class TransformerBlock(nn.Module):
    def __init__(self, model_params: ModelParameters, layers: list[type[nn.Module]], residual_connections: list[tuple[int, int]]):
        super().__init__()

        self.layers = nn.ModuleList()

        self.connections = residual_connections

        for layer in layers:
            self.layers.append(layer(model_params))

    def forward(self, x):

        residual_inputs = {}

        for i, layer in enumerate(self.layers):

            for start, end in self.connections:
                if start == i:
                    residual_inputs[start] = x

            x = layer(x)

            for start, end in self.connections:
                if end == i:
                    x = x + residual_inputs[start]

        return x
