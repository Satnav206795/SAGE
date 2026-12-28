import torch
from .layers.embeddings import Embedding
from .models.llm import LLM
from .models.params import ModelParameters
from pathlib import Path

MODEL_CONFIG_PATH = "config/model.yaml"

params = ModelParameters.from_yaml(Path(MODEL_CONFIG_PATH).resolve())

print(params) 