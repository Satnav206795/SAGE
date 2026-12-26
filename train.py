import torch
from layers.embeddings import Embedding

embedding = Embedding(8000, 256, 256)

tokens = torch.tensor([
    [12, 45, 67],
    [8, 21, 90]
])

output = embedding(tokens)

print(output.shape)