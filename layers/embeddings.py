import torch
import torch.nn as nn

# Encodes Meanings of each indivdual word
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dimensions: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dimensions)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embedding(tokens)


# Encodes position of each word
class PositionalEmbedding(nn.Module):
    def __init__(self, max_sequence_length: int, embedding_dimensions: int):
        super().__init__()
        self.embedding = nn.Embedding(max_sequence_length, embedding_dimensions)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.embedding(positions)

# Final Layer - Just adds the 2 Sub-Layers together
class Embedding(nn.Module):
    def __init__(self, vocab_size: int, max_sequence_length: int, embedding_dimensions: int):
        super().__init__()
        self.tokenEmbedding = TokenEmbedding(vocab_size, embedding_dimensions)
        self.positionalEmbedding = PositionalEmbedding(max_sequence_length, embedding_dimensions)

    def forward(self, tokens):

        tokenEmbedding = self.tokenEmbedding(tokens)
        positionalEmbedding = self.positionalEmbedding(torch.arange(tokens.shape[1]))

        return tokenEmbedding + positionalEmbedding