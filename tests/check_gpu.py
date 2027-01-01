import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

print("GPU:", torch.cuda.get_device_name(0))