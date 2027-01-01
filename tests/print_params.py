from pathlib import Path
from ..models.params import ModelParameters

MODEL_CONFIG_PATH = "config/model.yaml"

params = ModelParameters.from_yaml(Path(MODEL_CONFIG_PATH).resolve())

print(params)