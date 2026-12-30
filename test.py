import torch
from .layers.embeddings import Embedding
from .layers.multi_head_attention import SelfAttention, MultiHeadAttention
from .models.llm import LLM
from .models.params import ModelParameters
from pathlib import Path

MODEL_CONFIG_PATH = "config/model.yaml"

params = ModelParameters.from_yaml(Path(MODEL_CONFIG_PATH).resolve())

print(params)

# Embedding
embedding = Embedding(params)

tokens = torch.tensor([[12, 45, 78]], dtype=torch.long)

embedded = embedding(tokens)
print("\nEmbedding shape:", embedded.shape)


# Single-head attention
self_attention = SelfAttention(
    params.embedding_dimensions,
    params.embedding_dimensions // params.heads
)

attention_output = self_attention(embedded[0])
print("Single-head attention output shape:", attention_output.shape)


# Multi-head attention
multi_head_attention = MultiHeadAttention(params)

multi_head_output = multi_head_attention(embedded[0])
print("Multi-head attention output shape:", multi_head_output.shape)


# Gradient test
loss = multi_head_output.sum()
loss.backward()

print("\nGradient tests:")

for i, head in enumerate(multi_head_attention.heads):
    print(f"\nHead {i + 1}:")
    print("Query:", head.query.w.grad is not None)
    print("Key:", head.key.w.grad is not None)
    print("Value:", head.value.w.grad is not None)

print("\nFinal transformation:")
print("Weights:", multi_head_attention.output_transformation.w.grad is not None)
print("Bias:", multi_head_attention.output_transformation.b.grad is not None)