import torch
from .layers.embeddings import Embedding
from .layers.multi_head_attention import MultiHeadAttention
from .models.llm import LLM
from .layers.normalisation import Normalisation
from .layers.feed_forward import FeedForward
from .models.params import ModelParameters
from pathlib import Path

MODEL_CONFIG_PATH = "config/model.yaml"

params = ModelParameters.from_yaml(Path(MODEL_CONFIG_PATH).resolve())

print(params)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))


# Embedding
print("\n--- Embedding ---")

embedding = Embedding(params).to(device)

tokens = torch.tensor([[12, 45, 78]], dtype=torch.long, device=device)

embedded = embedding(tokens)

print("Output:", embedded.shape, embedded.device)

embedded.sum().backward()

print("Gradients:", any(p.grad is not None for p in embedding.parameters()))


# Multi-Head Attention
print("\n--- Multi-Head Attention ---")

multi_head_attention = MultiHeadAttention(params).to(device)

attention_output = multi_head_attention(embedded.detach()[0])

print("Output:", attention_output.shape, attention_output.device)

attention_output.sum().backward()

print("Gradients:", any(p.grad is not None for p in multi_head_attention.parameters()))


# FeedForward
print("\n--- FeedForward ---")

feed_forward = FeedForward(params).to(device)

random_input = torch.randn(3, params.embedding_dimensions, device=device)

feed_forward_output = feed_forward(random_input)

print("Output:", feed_forward_output.shape, feed_forward_output.device)

feed_forward_output.sum().backward()

print("Gradients:", any(p.grad is not None for p in feed_forward.parameters()))


# Normalisation
print("\n--- Normalisation ---")

normalisation = Normalisation(params).to(device)

random_input = torch.randn(
    3,
    params.embedding_dimensions,
    device=device
)

normalisation_output = normalisation(random_input)

print("Output:", normalisation_output.shape, normalisation_output.device)

# Check output shape
assert normalisation_output.shape == random_input.shape

# Check gradients
normalisation_output.sum().backward()

print(
    "Gamma gradients:",
    normalisation.gamma.grad is not None
)

print(
    "Beta gradients:",
    normalisation.beta.grad is not None
)

assert normalisation.gamma.grad is not None
assert normalisation.beta.grad is not None

torch.cuda.synchronize()

print("\nGPU tests completed successfully!")