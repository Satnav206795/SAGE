import torch.nn as nn
from .params import ModelParameters

class LLM(nn.Module):
    def __init__(self, model_params: ModelParameters, modules: nn.ModuleList):
        super().__init__()

        self.layers = nn.ModuleList()

        for module in modules:
            self.layers.append(module(model_params))

    def forward(self, input):
        for layer in self.layers:
            input = layer(input)

        return input