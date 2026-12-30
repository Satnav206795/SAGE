import torch
import torch.nn as nn
from ..models.params import ModelParameters

class LinearTransformation(nn.Module):
    def __init__(self, embedding_dimensions: int):
        super().__init__()

        self.embedding_dimensions = embedding_dimensions

        #Matricies
        self.w = nn.Parameter(torch.randn(embedding_dimensions, embedding_dimensions))
        self.b = nn.Parameter(torch.zeros(embedding_dimensions))


    def forward(self, input: torch.Tensor) -> torch.Tensor:

        output = torch.zeros(input.shape[0], self.embedding_dimensions, device=input.device)

        for token in range(input.shape[0]):
            for i in range(self.embedding_dimensions):
                for j in range(self.embedding_dimensions):
                    output[token][i] += input[token][j] * self.w[i][j]  # Row, Column

                output[token][i] += self.b[i]

        return output


class SelfAttention(nn.Module):
    def __init__(self, params: ModelParameters):
        super().__init__()

        self.query = LinearTransformation(params.embedding_dimensions)
        self.key = LinearTransformation(params.embedding_dimensions)
        self.value = LinearTransformation(params.embedding_dimensions)

    def forward(self, input):

        query = self.query(input)
        key = self.key(input)
        value = self.value(input)

        
