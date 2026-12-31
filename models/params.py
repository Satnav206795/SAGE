from dataclasses import dataclass
import yaml
from pathlib import Path

@dataclass
class ModelParameters:
    embedding_dimensions: int
    vocab_size: int
    max_sequence_length: int
    heads: int
    feed_forward_dimensions: int
    eps: float
    num_transformer_blocks: int

    @classmethod
    def from_yaml(cls, file_path: str | Path):
        with open(file_path, "r") as f:
            data = yaml.safe_load(f)

        return cls(**data)
