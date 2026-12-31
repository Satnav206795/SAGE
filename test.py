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
from .layers.lm_head import LMHead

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
myLLM = LLM(params, [Embedding, *[TransformerBlock(params, [Normalisation, MultiHeadAttention, Normalisation, FeedForward]) for _ in range(params.num_transformer_blocks)], Normalisation, LMHead])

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

assert output.shape == (2, 8, params.vocab_size)
assert torch.allclose(
    output.sum(dim=-1),
    torch.ones(2, 8, device=device),
    atol=1e-5
)
assert output.device == device

# Gradient test
output.sum().backward()

print(
    "Gradients:",
    all(p.grad is not None for p in myLLM.parameters())
)

print("LLM test passed!")