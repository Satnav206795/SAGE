#Torch
import torch
import torch.nn as nn

#Model
from .models.llm import LLM
from .models.transformer import TransformerBlock
from .models.params import ModelParameters

#Layers
from .layers.embeddings import Embedding
from .layers.multi_head_attention import MultiHeadAttention
from .layers.normalisation import Normalisation
from .layers.feed_forward import FeedForward

#Other
from pathlib import Path

#Setup
MODEL_CONFIG_PATH = "config/model.yaml"

params = ModelParameters.from_yaml(Path(MODEL_CONFIG_PATH).resolve())

print(params)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))


#Testing
myTBlock = TransformerBlock(params, [Normalisation, MultiHeadAttention, Normalisation, FeedForward])
myLLM = LLM(params, [Embedding, *[myTBlock for _ in range(params.num_transformer_blocks)], Normalisation])


# LLM
print("\n--- LLM ---")

myLLM = myLLM.to(device)

tokens = torch.randint(
    0,
    params.vocab_size,
    (2, 8),
    dtype=torch.long,
    device=device
)

output = myLLM(tokens)

print("Output:", output.shape)
print("Device:", output.device)

assert output.shape == (2, 8, params.embedding_dimensions)
assert output.device == device

# Gradient test
output.sum().backward()

print(
    "Gradients:",
    all(p.grad is not None for p in myLLM.parameters())
)

print("LLM test passed!")