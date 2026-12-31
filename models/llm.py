import torch.nn as nn
from .params import ModelParameters
from .transformer import TransformerBlock

class LLM(nn.Module):
    def __init__(self, model_params: ModelParameters, layers: list[type[nn.Module]]):
        super().__init__()

        self.layers = nn.ModuleList()

        for layer in layers:
            if isinstance(layer, TransformerBlock):
                self.layers.append(layer)
            else:
                self.layers.append(layer(model_params))

    def forward(self, input):
        for layer in self.layers:
            input = layer(input)

        return input