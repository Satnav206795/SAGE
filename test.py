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
from transformers import AutoTokenizer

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

myLLM = myLLM.to(device)

tokenizer = AutoTokenizer.from_pretrained("gpt2")

encoded = tokenizer("The cat sat and", return_tensors="pt")
tokens = encoded["input_ids"].to(device)

output = myLLM(tokens)

predicted_token = output[:, -1, :].argmax(dim=-1)
print("Predicted next token:", tokenizer.decode(predicted_token[0]))

print("Input:", tokenizer.decode(tokens[0]))
print("Input shape:", tokens.shape)
print("Output shape:", output.shape)