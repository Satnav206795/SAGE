import torch
import torch.nn as nn
from ..models.params import ModelParameters
from .linear_transformation import LinearTransformation

class SelfAttention(nn.Module):
    def __init__(self, embedding_dimensions: int, head_dimensions: int):
        super().__init__()

        self.head_dimensions = head_dimensions

        self.square_root_embedding_dims = head_dimensions ** 0.5

        self.query = LinearTransformation(embedding_dimensions, head_dimensions)
        self.key = LinearTransformation(embedding_dimensions, head_dimensions)
        self.value = LinearTransformation(embedding_dimensions, head_dimensions)

    def forward(self, input: torch.Tensor) -> torch.Tensor:

        querys = self.query(input)
        keys = self.key(input)
        values = self.value(input)

        scores = torch.zeros(input.shape[0], input.shape[0], device=input.device)

        for i in range(input.shape[0]): #For each query
            for j in range(input.shape[0]): #For each key
                scores[i][j] = torch.dot(querys[i], keys[j])

        scores /= self.square_root_embedding_dims #Scale

        # Causal masking
        for i in range(input.shape[0]):
            for j in range(i + 1, input.shape[0]):
                scores[i][j] = float("-inf")

        attention_w = torch.softmax(scores, dim=-1)

        output = torch.zeros(input.shape[0], self.head_dimensions, device=input.device)

        for token in range(input.shape[0]):
            for i in range(input.shape[0]):
                for j in range(self.head_dimensions):
                    output[token][j] += attention_w[token][i] * values[i][j] # token = query/output token, i = value token (attention column), j = embedding dimension

        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, params: ModelParameters):
        super().__init__()

        self.embedding_dimensions = params.embedding_dimensions
        self.num_heads = params.heads
        
        self.heads_dimensions = params.embedding_dimensions // params.heads

        self.heads = nn.ModuleList([SelfAttention(params.embedding_dimensions,  self.heads_dimensions) for _ in range(params.heads)]) #Create each head

        self.output_transformation = LinearTransformation(self.embedding_dimensions,self.embedding_dimensions)


    def forward(self, input: torch.Tensor) -> torch.Tensor:

        
        batch_outputs = []

        for batch in range(input.shape[0]):
            sequence = input[batch]

            heads_outputs = []

            for i in range(self.num_heads):
                heads_outputs.append(self.heads[i](sequence))

            output = torch.cat(heads_outputs, dim=-1)
            output = self.output_transformation(output)

            batch_outputs.append(output)

        return torch.stack(batch_outputs, dim=0)