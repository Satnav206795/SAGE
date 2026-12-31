import torch
import torch.nn as nn
from ..models.params import ModelParameters

class Normalisation(nn.Module):
    def __init__(self, params: ModelParameters):
        super().__init__()

        self.eps = params.eps

        self.gamma = nn.Parameter(torch.ones(params.embedding_dimensions))
        self.beta = nn.Parameter(torch.zeros(params.embedding_dimensions))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        mean = input.mean(dim=-1, keepdim=True)

        difference = input - mean
        difference = difference.square()

        variance = difference.mean(dim=-1, keepdim=True)

        deviation = torch.sqrt(variance + self.eps)

        output = (input - mean) / deviation

        return output * self.gamma + self.beta