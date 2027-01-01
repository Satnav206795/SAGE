import torch
import torch.nn as nn
from ..models.params import ModelParameters

# Encodes Meanings of each indivdual word
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dimensions: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dimensions)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embedding(tokens)

# Encodes position of each word
class PositionalEmbedding(nn.Module):
    def __init__(self, max_sequence_length: int, embedding_dimensions: int):
        super().__init__()
        self.embedding = nn.Embedding(max_sequence_length, embedding_dimensions)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.embedding(positions)

# Final Layer - Just adds the 2 Sub-Layers together
class Embedding(nn.Module):
    def __init__(self, params: ModelParameters):
        super().__init__()
        self.tokenEmbedding = TokenEmbedding(params.vocab_size, params.embedding_dimensions)
        self.positionalEmbedding = PositionalEmbedding(params.max_sequence_length, params.embedding_dimensions)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokenEmbedding = self.tokenEmbedding(tokens)

        positions = torch.arange(tokens.shape[1], device=tokens.device)
        positionalEmbedding = self.positionalEmbedding(positions)

        return tokenEmbedding + positionalEmbedding