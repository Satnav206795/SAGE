import torch.nn as nn
from .params import ModelParameters

class TransformerBlock(nn.Module):
    def __init__(self, model_params: ModelParameters, layers: list[type[nn.Module]]):
        super().__init__()

        self.layers = nn.ModuleList()

        for layer in layers:
            self.layers.append(layer(model_params))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x
