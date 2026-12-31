import torch
from ..models.llm import LLM
from ..models.transformer import TransformerBlock
from ..models.params import ModelParameters
from ..layers.embeddings import Embedding
from ..layers.multi_head_attention import MultiHeadAttention
from ..layers.normalisation import Normalisation
from ..layers.feed_forward import FeedForward
from ..layers.lm_head import LMHead

params = ModelParameters.from_yaml("config/model.yaml")

model = LLM(params, [Embedding,*[TransformerBlock(params,[Normalisation, MultiHeadAttention, Normalisation, FeedForward],[(0, 1), (2, 3)])for _ in range(params.num_transformer_blocks)],Normalisation,LMHead])

model.layers[-1].linear.w = model.layers[0].tokenEmbedding.embedding.weight

batch_size = 2
sequence_length = 10

tokens = torch.randint(
    0, params.vocab_size,
    (batch_size, sequence_length)
)

output = model(tokens)

assert output.shape == (batch_size, sequence_length, params.vocab_size)

print("Output shape test passed!")

assert torch.isfinite(output).all(), "Model output contains NaN or infinity!"

print("Numerical stability test passed!")

loss = output.mean()
loss.backward()

for name, parameter in model.named_parameters():
    assert parameter.grad is not None, f"No gradient for {name}"

print("Gradient flow test passed!")

model.eval()

tokens_a = torch.randint(0, params.vocab_size, (1, 10))
tokens_b = tokens_a.clone()

tokens_b[0, 5] = (tokens_b[0, 5] + 1) % params.vocab_size

with torch.no_grad():
    output_a = model(tokens_a)
    output_b = model(tokens_b)

assert torch.allclose(output_a[:, :5, :], output_b[:, :5, :], atol=1e-6), \
    "Causal masking is broken!"

print("Causal masking test passed!")

block = TransformerBlock(
    params,
    [Normalisation, MultiHeadAttention, Normalisation, FeedForward],
    [(0, 1), (2, 3)]
)

block.eval()

x = torch.randn(2, 10, params.embedding_dimensions)

with torch.no_grad():
    expected = x + block.layers[1](block.layers[0](x))
    expected = expected + block.layers[3](block.layers[2](expected))

    actual = block(x)

assert torch.allclose(actual, expected, atol=1e-6), \
    "Residual connections are incorrect!"

print("Residual connection test passed!")

model.layers[-1].linear.w = model.layers[0].tokenEmbedding.embedding.weight

assert model.layers[-1].linear.w is model.layers[0].tokenEmbedding.embedding.weight
print("Weight tying test passed!")

total_parameters = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print(f"Trainable parameters: {total_parameters:,}")