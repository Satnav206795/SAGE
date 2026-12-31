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

total_parameters = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print(f"Trainable parameters: {total_parameters:,}")