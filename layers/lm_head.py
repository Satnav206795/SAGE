import torch
import torch.nn as nn
from .linear_trandformation import LinearTransformation
from ..models.params import ModelParameters

class LMHead(nn.Module):
    def __init__(self, params: ModelParameters):
        super().__init__()

        self.linear = LinearTransformation(params.embedding_dimensions, params.vocab_size)

    def forward(self, input: torch.Tensor) -> torch.Tensor:

        logits = self.linear(input)

        probabilities = torch.softmax(logits, dim=-1)

        return probabilities