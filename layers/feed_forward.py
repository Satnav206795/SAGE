import torch
import torch.nn as nn
from ..models.params import ModelParameters
from .linear_trandformation import LinearTransformation

class FeedForward(nn.Module):
    def __init__(self, params: ModelParameters):
        super().__init__()

        self.linear1 = LinearTransformation(params.embedding_dimensions, params.feed_forward_dimensions)
        self.linear2 = LinearTransformation(params.feed_forward_dimensions, params.embedding_dimensions)
        self.activation = nn.GELU()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = self.linear1(input)
        output = self.activation(output)
        output = self.linear2(output)

        return output